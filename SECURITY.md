# Security

auguRL runs on your own machine and on your own data. It offers no network
service. A training starts the processes of Ray on the local machine, which
talk to each other over local ports.

Two things to know:

- A settings file can name a class of your own as the scorer
  (`producer: package.module:Name`). The package imports and runs it. Read a
  settings file that you did not write before you train with it.
- A run folder holds saved policies, which are loaded with Python's pickle
  and PyTorch. Continue or judge only run folders that you trust.

## Reporting a vulnerability

Please do not open a public issue. Use "Report a vulnerability" under the
Security tab of the repository on GitHub, which reaches the maintainer in
private. Only the newest version is corrected.
