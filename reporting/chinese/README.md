# Chinese experiment reports

Build the one-page stage ranking and the seven-page study report using the published aggregate measurements. The renderer uses the same report sections as the study’s bilingual HTML generator in `scripts/report_sequential_method_ranking.py`.

From the repository root, run:

```sh
python -m pip install matplotlib numpy pypdf
python reporting/chinese/build.py --output rendered-reports
```

Use Python 3.10 or later. PDF printing requires Microsoft Edge, Google Chrome, or Chromium and a Chinese font such as Microsoft YaHei. If the browser is outside the usual install locations, pass `--browser "/path/to/browser"`. For HTML output alone, pass `--html-only`. The PDF check verifies the page counts (one and seven) and five published WER values in both files.

## Inputs

- `inputs/original_five_pages.html` is the original editable, self-contained five-page report. The full renderer updates its scope statements and inserts the four-method comparison on pages 5 and 6.
- `inputs/measurements.json` holds the final development/test measurements, rankings, held-out pairwise results, full-FT and adapter checkpoint-selection details, pooled sensitivity results, and the independent target and corpus-level verification totals used on the published pages. It contains aggregate values only.
- `inputs/provenance.json` records the publication date and SHA-256 checksums of the five original inputs. The measurement sources in the study outputs are `sequential_method_ranking.json`, `deployments.json`, `independent_prediction_audit.json` and `whisper18781-independent-target-primary.json`.

The one-page report uses data from the completed 1,011-recording held-out comparison. The full report preserves the five original pages of earlier experiments and adds two pages scored in the common Windows inference environment. The included inputs correspond to the completed study with seed 18781. The original training and evaluation code can recompute results from the datasets and model weights. PDF metadata, fonts and letter spacing can depend on the host browser.

