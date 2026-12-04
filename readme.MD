# Data Governance Framework for Vertical Federated Learning

This fork of the original [Scattered-Directive](https://github.com/DYNAMOS-UVA/Scattered-Directive) project serves as the codebase for my bachelor thesis. The thesis extends the original VFL workflow by embedding the Policy-as-Code language **eFLINT** as an active middleware layer, translating obligations from the **GDPR**, **EU Data Act**, and **Electricity Directive** into executable policies that enforce compliance before every training round.

The original VFL training loop — client/server model definitions, embedding computation, and gradient exchange — is taken from the Scattered-Directive baseline. The following components are new additions from this thesis:

- [eFLINT Specification](https://github.com/Ericmolenaar/Scattered-Directive/tree/thesisEric/data%20governance%20framework) — normative act chain encoding the regulatory obligations
- [Integration scripts](https://github.com/Ericmolenaar/Scattered-Directive/tree/thesisEric/VFL/eFLINT_integrations) — `VFL_governance_framework_eFLINT_integration.py` (full 6-step chain) and `VFL_governance_framework_eFLINT_integration_lite.py` (2-step subset for overhead benchmarking)

The original deployment and other project material are in `backup`. These files
have been moved without updating their paths and are not maintained as a working
deployment in that location. Simulation datasets, scripts, policies, and results
remain in their original locations.

## Run the local simulation

These scripts run a local simulation; they do not deploy the distributed DYNAMOS system.
From the repository root in PowerShell, create or activate a Python environment and install:

```powershell
python -m pip install -r .\VFL\eFLINT_integrations\requirements.txt
```

The default dataset is `house_energy_consumption\recs2015_public_v4.csv`.
The eFLINT specifications are loaded from `data governance framework`.

The following commands use Docker and an existing `eflint:latest` image. Start Docker
Desktop first. If you do not have the image, follow the Docker build instructions in
the [eFLINT Haskell implementation](https://gitlab.com/eflint/haskell-implementation).
Alternatively, omit `--docker-image` to use `eflint-repl` on PATH, or use
`--eflint-project C:\path\to\haskell-implementation` to run it with Cabal.

```powershell
# Short full-policy run
python .\VFL\eFLINT_integrations\VFL_governance_framework_eFLINT_integration.py --docker-image eflint:latest --rounds 2

# Simulate consent withdrawal before round 2
python .\VFL\eFLINT_integrations\VFL_governance_framework_eFLINT_integration.py --docker-image eflint:latest --rounds 2 --withdraw-consent-round 2

# Shorter policy chain
python .\VFL\eFLINT_integrations\VFL_governance_framework_eFLINT_integration_lite.py --docker-image eflint:latest --rounds 2

# Training baseline without policy checks
python .\VFL\eFLINT_integrations\VFL_governance_framework_eFLINT_integration.py --without-eflint --rounds 2
```

Omit `--rounds` for the original 220 rounds. Each successful round prints its
policy result and training accuracy. With withdrawal in round 2, the second round
prints `COMPLIANCE VIOLATION` and training is blocked. Results and timings are
written to a timestamped JSON file in `run_dumps`; `compliant` is `null` when
policy checks are disabled. The accuracy is measured on the training data.

The full version reconstructs the policy scenario in a separate process to test
authorization expiration; it does not retain eFLINT state between rounds.
Timings include backend startup costs and are not directly comparable between
Docker, Cabal and a native executable.

To run the regression tests, including the Docker-backed eFLINT checks:

```powershell
$env:EFLINT_TEST_DOCKER_IMAGE = "eflint:latest"
python -m unittest discover -s .\VFL\eFLINT_integrations -p test_simulation.py
```
