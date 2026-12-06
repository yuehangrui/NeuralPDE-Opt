# Reporting security issues

For a sensitive issue, use GitHub private vulnerability reporting if it is enabled for this repository. Otherwise, open an issue requesting a private contact channel without posting the sensitive details. Do not include passwords, private keys, access tokens or private datasets in a public report.

For an ordinary numerical defect, use an issue with the source version, minimal configuration, command, environment and observed result. A failed accuracy criterion is useful scientific evidence and should be preserved separately from security reports.

Project checkpoint loaders use restricted data-only loading and validate expected schemas/identities. These checks reduce exposure; they do not make arbitrary external artifacts safe to execute. Only load checkpoints and scripts from sources you trust, and preserve supplied manifests when checking identities. This research package does not promise production service hardening or a fixed security response schedule.
