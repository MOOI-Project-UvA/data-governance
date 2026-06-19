# Data Governance Framework for Vertical Federated Learning

This fork of the original [Scattered-Directive](https://github.com/DYNAMOS-UVA/Scattered-Directive) project serves as the codebase for my bachelor thesis. The thesis extends the original VFL workflow by embedding the Policy-as-Code language **eFLINT** as an active middleware layer, translating obligations from the **GDPR**, **EU Data Act**, and **Electricity Directive** into executable policies that enforce compliance before every training round.

The new eFLINT specification and middleware integration can be found in the following directories:

- [eFLINT Specification](https://github.com/Ericmolenaar/Scattered-Directive/tree/thesisEric/data%20governance%20framework)
- [VFL Middleware Integration](https://github.com/Ericmolenaar/Scattered-Directive/tree/thesisEric/vfl)

To run the simulation, follow the same installation steps as the [regular Scattered-Directive setup](https://github.com/DYNAMOS-UVA/Scattered-Directive). The eFLINT Haskell REPL must also be installed separately from the [eFLINT GitLab repositories](https://gitlab.com/eflint).
