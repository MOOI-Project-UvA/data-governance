# Data Governance Framework for Vertical Federated Learning

This fork of the original [Scattered-Directive](https://github.com/DYNAMOS-UVA/Scattered-Directive) project serves as the codebase for my bachelor thesis. The thesis extends the original VFL workflow by embedding the Policy-as-Code language **eFLINT** as an active middleware layer, translating obligations from the **GDPR**, **EU Data Act**, and **Electricity Directive** into executable policies that enforce compliance before every training round.

The original VFL training loop — client/server model definitions, embedding computation, and gradient exchange — is taken from the Scattered-Directive baseline. The following components are new additions from this thesis:

- [eFLINT Specification](https://github.com/Ericmolenaar/Scattered-Directive/tree/thesisEric/data%20governance%20framework) — normative act chain encoding the regulatory obligations
- [Integration scripts](https://github.com/Ericmolenaar/Scattered-Directive/tree/thesisEric/VFL/eFLINT_integrations) — `VFL_governance_framework_eFLINT_integration.py` (full 6-step chain) and `VFL_governance_framework_eFLINT_integration_lite.py` (2-step subset for overhead benchmarking)

To run the simulation, follow the same installation steps as the [regular Scattered-Directive setup](https://github.com/DYNAMOS-UVA/Scattered-Directive). The eFLINT Haskell REPL must also be installed separately from the [eFLINT GitLab repositories](https://gitlab.com/eflint/haskell-implementation), and the path configured at the top of the script:

```python
EFLINT_DIR = r"path/to/haskell-implementation"
```

To run a 220-round compliant simulation:

```bash
python VFL_governance_framework_eFLINT_integration.py
```

To simulate a mid-training consent withdrawal, set `WITHDRAW_CONSENT_ROUND` to the desired round number at the top of the script:

```python
WITHDRAW_CONSENT_ROUND = 5
```
