"""Private Parquet and JSON outputs on the common original matrix IDs."""
import hashlib
import itertools
from pathlib import Path
import numpy as np
from sklearn.metrics import adjusted_rand_score
from .artifacts import write_json
from .partitions import checked_parent,direct_lineages,block_statistics
from .compare import effective_blocks,match_families
from .semantics import level_cards
from .corpus import sql_connect,copy_query


def _insert_columns(db,table,constants,columns,types):
    values=[*constants,*[np.asarray(c).tolist() for c in columns]]
    placeholders=["?"]*len(constants)+[f"unnest(?::{t}[])" for t in types]
    db.execute(f"INSERT INTO {table} SELECT "+",".join(placeholders),values)


def export_population(path,records,masks,norms,ids,keys,frequency,threads,memory_mb):
    with sql_connect(memory_mb,threads) as db:
        db.execute("""CREATE TABLE population(matrix_id BIGINT,term_id BIGINT,lemma VARCHAR,
            lexeme_uri VARCHAR,train_count BIGINT,train_doc_freq BIGINT,common_valid BOOLEAN)""")
        common=np.zeros(len(records),bool);common[ids]=True
        columns=list(zip(*records))
        _insert_columns(db,"population",[],[*columns,common],
                        ["BIGINT","BIGINT","VARCHAR","VARCHAR","BIGINT","BIGINT","BOOLEAN"])
        copy_query(db,"SELECT * FROM population ORDER BY matrix_id",path/"population.parquet")
        db.execute("""CREATE TABLE reliability(variant VARCHAR,matrix_id BIGINT,
                   raw_norm DOUBLE,valid BOOLEAN,common_valid BOOLEAN)""")
        for key in keys:
            _insert_columns(db,"reliability",[key],[np.arange(len(records)),norms[key],masks[key],common],
                            ["BIGINT","DOUBLE","BOOLEAN","BOOLEAN"])
        copy_query(db,"SELECT * FROM reliability ORDER BY variant,matrix_id",path/"reliability.parquet")


def _hash_labels(labels):
    return hashlib.sha256(np.ascontiguousarray(labels,dtype=np.int64).tobytes()).hexdigest()


def export_analysis(work,families,ids,freq,records,X,unit,lineages,config,threads,memory_mb):
    """families: method -> levels/raw/nested/scale labels; all use common IDs."""
    summary=[];cards=[];comparisons=[]
    cached_cards={}
    with sql_connect(memory_mb,threads) as db:
        db.execute("""CREATE TABLE partitions(method VARCHAR,level INTEGER,scale VARCHAR,
            nested BOOLEAN,matrix_id BIGINT,block_id BIGINT,raw_label BIGINT,is_noise BOOLEAN)""")
        db.execute("""CREATE TABLE parents(method VARCHAR,child_level INTEGER,parent_level INTEGER,
            child_block BIGINT,parent_block BIGINT,type_mass BIGINT,token_mass BIGINT)""")
        db.execute("""CREATE TABLE blocks(method VARCHAR,level INTEGER,block_id BIGINT,
            type_mass BIGINT,token_mass BIGINT,centroid_norm DOUBLE,rms_radius DOUBLE)""")
        db.execute("""CREATE TABLE lineages(variant VARCHAR,left_k INTEGER,right_k INTEGER,
            left_block BIGINT,right_block BIGINT,intersection BIGINT,left_size BIGINT,right_size BIGINT,
            jaccard DOUBLE,left_fraction DOUBLE,right_fraction DOUBLE,split_degree BIGINT,
            merge_degree BIGINT,centroid_cosine_distance DOUBLE)""")
        for name,f in families.items():
            for i,(labels,raw,scale) in enumerate(zip(f["levels"],f["raw"],f["scales"])):
                labels=np.asarray(labels,dtype=np.int64)
                raw=np.asarray(raw,dtype=np.int64)
                if labels.shape!=ids.shape or raw.shape!=ids.shape:
                    raise ValueError("Invalid export partition alignment")
                _insert_columns(db,"partitions",[name,i,str(scale),bool(f["nested"])],
                    [ids,labels,raw,raw<0],["BIGINT","BIGINT","BIGINT","BOOLEAN"])
                stats=block_statistics(unit,labels,freq)
                mass=stats["mass"];token=stats["token_mass"]
                _insert_columns(db,"blocks",[name,i],
                    [np.arange(len(mass)),mass,token,stats["centroid_norm"],stats["rms_radius"]],
                    ["BIGINT","BIGINT","BIGINT","DOUBLE","DOUBLE"])
                row=dict(method=name,level=i,scale=str(scale),nested=bool(f["nested"]),
                         blocks=len(mass),nontrivial=bool(1<len(mass)<len(ids)),
                         effective_blocks=effective_blocks(labels),token_effective_blocks=effective_blocks(labels,freq),
                         noise_types=int((raw<0).sum()),noise_tokens=int(freq[raw<0].sum()),
                         rms_radius=float(np.sqrt(np.average(stats["rms_radius"]**2,weights=mass))))
                summary.append(row)
                digest=_hash_labels(labels)
                if digest not in cached_cards:
                    cached_cards[digest]=level_cards(unit,labels,freq,records,X,ids,config.max_cards_per_level)
                cards.append(dict(method=name,level=i,scale=str(scale),**cached_cards[digest]))
                if f["nested"] and i+1<len(f["levels"]):
                    p=checked_parent(labels,f["levels"][i+1])
                    _insert_columns(db,"parents",[name,i,i+1],[np.arange(len(p)),p,mass,token],
                                    ["BIGINT","BIGINT","BIGINT","BIGINT"])
        fields=("left_block","right_block","intersection","left_size","right_size","jaccard",
                "left_fraction","right_fraction","split_degree","merge_degree","centroid_cosine_distance")
        for key,k1,k2,rows in lineages:
            if rows:
                # None is preserved as SQL NULL in the optional drift field.
                cols=[[r[field] for r in rows] for field in fields]
                _insert_columns(db,"lineages",[key,k1,k2],cols,
                    ["BIGINT"]*5+["DOUBLE"]*3+["BIGINT"]*2+["DOUBLE"])
        for table,order in (("partitions","method,level,matrix_id"),("parents","method,child_level,child_block"),
                            ("blocks","method,level,block_id"),("lineages","variant,left_k,right_k,left_block,right_block")):
            copy_query(db,f"SELECT * FROM {table} ORDER BY {order}",work/(table+".parquet"))
    # Primary type-based matching, secondary token-weighted VI. Limit AMI
    # pair cost explicitly; no unreported fallback to a different metric.
    for a,b in itertools.combinations(families,2):
        for row in match_families(families[a]["levels"],families[b]["levels"],freq,config,
                                  config.seed+len(comparisons)):
            i,j=row["left_level"],row["right_level"]
            if j is not None:
                shared=(families[a]["raw"][i]>=0)&(families[b]["raw"][j]>=0)
                row["joint_non_noise_types"]=int(shared.sum())
                row["joint_non_noise_coverage"]=float(shared.mean())
                if shared.sum()>=config.min_shared:
                    row["joint_non_noise_ari"]=float(adjusted_rand_score(
                        families[a]["levels"][i][shared],families[b]["levels"][j][shared]))
            comparisons.append(dict(left=a,right=b,**row))
    write_json(work/"levels.json",summary)
    write_json(work/"level_cards.json",dict(geometry="primary fixed unit vectors for all cards",
                   source="train counts and vocabulary only",levels=cards))
    write_json(work/"comparisons.json",comparisons)
    return dict(levels=summary,comparisons_count=len(comparisons),
                matched_comparisons=sum(r["status"]=="matched" for r in comparisons),
                ami_budget_skips=sum(r.get("ami_status")=="skipped_pair_budget" for r in comparisons),
                lineages_edges=sum(len(r[3]) for r in lineages),
                parents_scope="true nested branches only; independent k sweep never gets parent links")
