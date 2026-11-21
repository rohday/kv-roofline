# Azure LLM inference traces (2023)

`AzureLLMInferenceTrace_code.csv` and `AzureLLMInferenceTrace_conv.csv`, unchanged, from
https://github.com/Azure/AzurePublicDataset (`data/`, downloaded 2026-11-21). Columns: TIMESTAMP, ContextTokens,
GeneratedTokens.

License: Creative Commons Attribution 4.0 International (CC-BY 4.0), as stated by the dataset.

Attribution, as the dataset asks: P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki and R. Bianchini,
"Splitwise: Efficient generative LLM inference using phase splitting," in Proc. ISCA 2024.

Used by `kvroofline/workload/request_trace.py` for the check of the Phase 3 output-length grid
(`docs/phase3-requirements.md`, section "Output lengths against the Azure traces").
