# Property tests

A property test checks a rule across many generated inputs. Hypothesis searches for a small example that demonstrates a failure. These tests cover plans and budgets, connectivity scores, rewards and designation.

The default `gate` profile generates 25 reproducible examples per property, with no example database or per-example deadline. Set `AUGURL_HYPOTHESIS_PROFILE` to `explore` for 500 fresh examples per property. To run that profile from the repository root in PowerShell:

```powershell
$env:AUGURL_HYPOTHESIS_PROFILE = 'explore'
.\.venv\Scripts\python.exe -m pytest tests/properties -q -p no:cacheprovider
Remove-Item Env:AUGURL_HYPOTHESIS_PROFILE
```
