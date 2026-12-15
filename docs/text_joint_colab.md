# Text corpus joint research — Colab T4/L4

Open notebooks/23_text_joint_multiscale_t4_l4_colab.ipynb in Google Colab.
Select GPU (T4/L4) and Run all. First cell is the complete user configuration.
The executable source is pinned to 2aeab25daf54a7d92d70a65dbfc078c8660027d0.

Default PILOT selects up to three length-stratified documents and their
combined graph, two networks (ConceptNet and independent lexical
co-occurrence), and both Wishart and nSBM. It is an engineering pilot,
not a significance experiment. MULTISCALE adds token windows, position
permutation and p-sampled refits; CORPUS analyzes all documents; VALIDATION
enables expensive null ensembles. The plan reports exact task count and an
upper bound on number of model fits before training. More than 2000
potential H1 fits requires explicit allow_large_run.

The launcher stages manifest-verified occurrences, assertions and original
text files on a content-keyed local path. It does NOT copy the expanded
edges or concept_edges archives. Existing compact staged files are reused
after checksum verification. The mirror retains original manifests but
is intended for the catalogue and compact research readers, not archive
readers that require all edge parts.

For a missing source-root `COMPLETED`, the notebook defaults to
`ALLOW_MISSING_ROOT_MARKER=True`. The launcher verifies that the entire root
manifest matches the run contract, that document identities are unique and
safe, that each document has its own completion marker and matching
manifest, and that staged text/occurrences/assertions match the declared
SHA-256 digests. It then admits only the verified compact local mirror;
no source marker is written and no archived edge files are verified.
A partial or corrupt compact corpus is refused. The new default RUN_ID
`joint-t4l4-pilot-02` avoids colliding with older frozen revision/settings.
For subsequent recovery use the same new RUN_ID and AUTO.

The local DuckDB catalogue and launch plan are frozen and saved to Drive
before fitting. Experiment snapshots use the existing joint Drive
checkpoint implementation. AUTO resumes the same run identity after
loss of local files. Original corpus roots must still exist on Drive;
same local staging paths are recreated. No automatic deletion of locks
or old blobs. Clear stale locks only after confirming the prior process
has stopped. Changed configuration or sources require a new RUN_ID.

Resource policy: use the actual CPU budget; SQL threads and initial
memory limits depend on available RAM. graph-tool chooses number of
concurrent fits and OpenMP threads using its existing RAM/CPU budget;
Wishart uses its parallel extraction/VF2 scan and a CUDA typed-WL
kNN query batch sized against measured free VRAM and the node budget.
Outer graph tasks remain sequential, avoiding nested process-pool and
GPU memory oversubscription. CUDA is required by default for Wishart,
and a real CUDA kNN is checked before work. graph-tool is CPU-only.
The pilot cannot guarantee all tasks will fit memory or maximize
utilization on every graph. Frozen Wishart CPU workers must be available
on resume; larger jobs or tighter memory may still be skipped/refused.
There is no GPU support for every phase and no benchmark of real corpus
throughput.

Install a separate Python 3.12 micromamba environment with graph-tool
2.98 when needed, DuckDB 1.4.3, PyTorch 2.6.0/cu124 when GPU required.
The notebook uses a fresh `-py312-v2` local environment prefix, installs
DuckDB first from conda-forge (`python-duckdb=1.4.3`) with a fallback to
the exact binary wheel from PyPI, and checks its import and a real SQL
query. Colab-specific PIP_* settings are not inherited; pip uses explicit
package indexes for external downloads. Bootstrap subprocess output is
captured in local logs and printed on failure. The runner uses portable
`micromamba run -p PREFIX PREFIX/bin/python` without conda-specific capture
flags, and checks both Python 3.12 and sys.prefix. The existing v2 prefix
and RUN_ID are retained; successfully installed packages are reused. Editable installation uses
preinstalled build requirements without build isolation.
The notebook records numerical package versions and an explicit conda
lock when available; the bootstrap executable itself is not pinned.
Preflight runs actual graph-tool integration and CUDA kNN in that
environment. See the notebook for controls, settings, progress logs,
summary tables and resume. Checkpoint publication is at existing
model/level/task boundaries, not every iteration.

Not implemented by this notebook: dependency parsing, nonlinear
Haken/slaving validation, and statistical W/S/I estimation. The joint
self-similarity diagnostics remain finite/conditional.
