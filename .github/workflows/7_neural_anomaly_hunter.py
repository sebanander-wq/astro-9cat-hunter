name: 7 - PyTorch Beta-VAE Neural Ranker & Zenodo/AMAVET Visualizer

on:
  workflow_dispatch:
    inputs:
      verify_budget_min:
        description: "Max. minut na online overovanie (SIMBAD/Gaia/SBDB)"
        default: "35"
      cache_ttl_days:
        description: "Ako dlho (dni) plati cache overenia"
        default: "14"
      commit_plots:
        description: "Commitnut aj PNG grafy (true/false)"
        default: "true"
      soft_checks:
        description: "Doplnkove kontroly VSX (premenne) a TOI (tranzity) 1/0"
        default: "1"
      input_exclude:
        description: "Regex na vylucenie vstupnych suborov (napr. TEST_|RAW_), prazdne = nic"
        default: ""
  schedule:
    - cron: '55 */6 * * *'

permissions:
  contents: write

concurrency:
  group: neural-ranker-group
  cancel-in-progress: false

env:
  MPLBACKEND: Agg
  PYTHONUNBUFFERED: "1"
  PIP_DISABLE_PIP_VERSION_CHECK: "1"

jobs:
  neural-rank-and-plot:
    runs-on: ubuntu-latest
    timeout-minutes: 60

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Check input data
        id: inputs
        run: |
          n=$(find OBJEVY -type f -name '*.csv' \
                ! -name 'MASTER_*' ! -name 'REJECTED_*' ! -name 'PENDING_*' \
                ! -name 'RECLASSIFICATION_*' ! -name 'INPUT_INVENTORY*' ! -name '.*' \
                ! -path '*PLOTS_*' 2>/dev/null | wc -l)
          echo "Najdenych vstupnych CSV: $n"
          if [ "$n" -gt 0 ]; then
            echo "found=true" >> "$GITHUB_OUTPUT"
          else
            echo "found=false" >> "$GITHUB_OUTPUT"
            echo "::notice::Pod OBJEVY/ nie su ziadne vstupne CSV - nie je co overovat."
          fi

      - name: Set up Python
        if: steps.inputs.outputs.found == 'true'
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Cache pip
        if: steps.inputs.outputs.found == 'true'
        uses: actions/cache@v4
        with:
          path: ~/.cache/pip
          key: pip-neural-${{ runner.os }}-py311-${{ hashFiles('.github/workflows/7_neural_anomaly_hunter.yml') }}

      - name: Install PyTorch (CPU) & dependencies
        if: steps.inputs.outputs.found == 'true'
        run: |
          python -m pip install --upgrade pip
          pip install torch --index-url https://download.pytorch.org/whl/cpu
          pip install numpy pandas scikit-learn matplotlib astropy requests

      - name: Run verification, Beta-VAE ranking & 300 DPI plots
        if: steps.inputs.outputs.found == 'true'
        env:
          VERIFY_BUDGET_MIN: ${{ github.event.inputs.verify_budget_min || '35' }}
          CACHE_TTL_DAYS: ${{ github.event.inputs.cache_ttl_days || '14' }}
          SOFT_CHECKS: ${{ github.event.inputs.soft_checks || '1' }}
          INPUT_EXCLUDE: ${{ github.event.inputs.input_exclude || '(?!)' }}
        run: python -u .github/workflows/7_neural_anomaly_hunter.py

      - name: Upload plots & catalog as artifact
        if: always() && steps.inputs.outputs.found == 'true'
        uses: actions/upload-artifact@v4
        with:
          name: neural-ranker-output
          path: |
            OBJEVY/MASTER_NEURAL_RANKED_NO_SIMBAD.csv
            OBJEVY/SUMMARY_NEURAL.md
            OBJEVY/REJECTED_KNOWN.csv
            OBJEVY/PENDING_CHECK.csv
            OBJEVY/RECLASSIFICATION_REPORT.csv
            OBJEVY/INPUT_INVENTORY.csv
            OBJEVY/PLOTS_ZENODO_AMAVET/
          if-no-files-found: ignore
          retention-days: 14

      - name: Commit results
        if: success() && steps.inputs.outputs.found == 'true'
        env:
          COMMIT_PLOTS_INPUT: ${{ github.event.inputs.commit_plots }}
        run: |
          git config user.name "Neural Ranker Bot"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

          # CSV/MD sa commituju vzdy; PNG len pri rucnom behu alebo 1x denne (00:55 UTC),
          # inak by 300 DPI obrazky zbytocne nafukovali repozitar.
          paths="OBJEVY/MASTER_NEURAL_RANKED_NO_SIMBAD.csv OBJEVY/.verification_cache.csv OBJEVY/SUMMARY_NEURAL.md OBJEVY/REJECTED_KNOWN.csv OBJEVY/PENDING_CHECK.csv OBJEVY/RECLASSIFICATION_REPORT.csv OBJEVY/INPUT_INVENTORY.csv"
          if [ "${{ github.event_name }}" = "workflow_dispatch" ]; then
            [ "$COMMIT_PLOTS_INPUT" != "false" ] && paths="$paths OBJEVY/PLOTS_ZENODO_AMAVET"
          elif [ "$(date -u +%H)" = "00" ]; then
            paths="$paths OBJEVY/PLOTS_ZENODO_AMAVET"
          fi

          for p in $paths; do
            if [ -e "$p" ]; then git add -A -- "$p"; fi
          done
          # smazane subory (napr. PENDING_CHECK.csv po uspesnom overeni)
          git add -u -- OBJEVY/PENDING_CHECK.csv 2>/dev/null || true

          if git diff --staged --quiet; then
            echo "Ziadne zmeny na commit."
            exit 0
          fi
          git commit -m "Neural Ranker: aktualizovany zebricek a grafy [skip ci]"

          for i in 1 2 3 4 5; do
            git pull --rebase --autostash origin "${GITHUB_REF_NAME}" \
              && git push origin "HEAD:${GITHUB_REF_NAME}" && exit 0
            echo "Push zlyhal (pokus $i), skusam znova..."
            sleep $((i * 5))
          done
          echo "::error::Nepodarilo sa pushnut zmeny."
          exit 1
