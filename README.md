# Small LLM component probes

This project is an initial sample study of using small, composable plugins to
inspect inference behavior in five model components: feed-forward network
(FFN), attention, residual paths, normalization, and output projection. A sixth
hardware-blueprint plugin turns a GPT-2 model configuration into a SystemVerilog
control-sequencer sketch and an initial datapath/storage brief. These tools
collect lightweight signals to help prioritize optimization experiments; they
do not automatically change model settings or prove that a model is optimal.

The study write-up, measured results, and draft Zenodo metadata are in
[study/](./study/). The recorded run report is [hardware_report.md](./hardware_report.md).

## Run

```powershell
python -m pip install -r requirements.txt
python llm_hardware_check.py
```

By default the runner loads `sshleifer/tiny-gpt2`, generates eight tokens in
three measured runs, writes `hardware_report.md`, and emits the corresponding
`hardware_report.sv` sketch. The first run may download the checkpoint. Choose
a different model or workload with:

```powershell
python llm_hardware_check.py --model sshleifer/tiny-gpt2 --max-new-tokens 8 --runs 3 --device auto
```

Use `--device cpu` or `--device cuda` to select a backend explicitly. CUDA is
available only when the installed PyTorch build supports it. Residual checks
compare each transformer block's input and output; they are stability proxies,
not isolated residual-add timings. Per-module hooks and synchronization add
measurement overhead, so use this report to guide—not replace—benchmarking with
the production model and workload. The generated RTL is an architectural
control shell only: it is not a complete inference engine and must not be used
to claim functional or hardware performance without implementing and verifying
the datapath. Non-GPT-2 architectures are reported as unsupported by this
initial RTL sequencing template.

Run the lightweight plugin tests with:

```powershell
python -m unittest discover -s tests -v
```

## Study package

See [study/SAMPLE_STUDY.md](./study/SAMPLE_STUDY.md) for the question, method,
observations, limitations, and follow-up plan. Before a Zenodo deposit, replace
the author placeholder in [study/zenodo.json](./study/zenodo.json), confirm the
study text and measured snapshot, and select the intended license in Zenodo.
