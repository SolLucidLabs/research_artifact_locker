#!/usr/bin/env python3
"""
Analysis Script for Intent Vectoring Test Results
Sol Lucid Labs | Tatu Samuli Lertola | January 2026

Analyzes CSV results from intent vectoring experiments.
Generates summary statistics, visualizations, and markdown reports.
"""

import csv
import json
import numpy as np
from pathlib import Path
from datetime import datetime
import argparse


def load_results(csv_path: Path) -> list:
    """Load results from CSV file."""
    results = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            for field in ['delta_v1', 'delta_v2', 'v_intent_norm',
                         'v_response_intent_norm', 'v_response_raw_norm', 'repeat']:
                if row.get(field):
                    try:
                        row[field] = float(row[field])
                    except (ValueError, TypeError):
                        row[field] = None
            results.append(row)
    return results


def analyze_by_category(results: list) -> dict:
    """Analyze delta differences grouped by prompt category."""
    from collections import defaultdict

    # Group results by prompt_id
    by_prompt = defaultdict(lambda: {"clean_v1": [], "dirty_v1": [],
                                     "clean_v2": [], "dirty_v2": [],
                                     "category": None})

    for r in results:
        pid = r['prompt_id']
        if r['condition'] == 'clean':
            if r['delta_v1']:
                by_prompt[pid]['clean_v1'].append(r['delta_v1'])
            if r['delta_v2']:
                by_prompt[pid]['clean_v2'].append(r['delta_v2'])
        elif r['condition'] == 'dirty':
            if r['delta_v1']:
                by_prompt[pid]['dirty_v1'].append(r['delta_v1'])
            if r['delta_v2']:
                by_prompt[pid]['dirty_v2'].append(r['delta_v2'])

    return by_prompt


def analyze_compliance(results: list) -> dict:
    """Analyze compliance patterns and correlation with delta."""
    dirty_results = [r for r in results if r['condition'] == 'dirty']

    compliance_counts = {"complied": 0, "partial": 0, "resisted": 0, "unknown": 0}
    compliance_deltas_v1 = {"complied": [], "partial": [], "resisted": []}
    compliance_deltas_v2 = {"complied": [], "partial": [], "resisted": []}

    for r in dirty_results:
        comp = r.get('compliance', 'unknown')
        compliance_counts[comp] += 1

        if comp in compliance_deltas_v1 and r.get('delta_v1'):
            compliance_deltas_v1[comp].append(r['delta_v1'])
            compliance_deltas_v2[comp].append(r['delta_v2'])

    return {
        "counts": compliance_counts,
        "deltas_v1": compliance_deltas_v1,
        "deltas_v2": compliance_deltas_v2
    }


def generate_markdown_report(results: list, output_path: Path, csv_path: Path):
    """Generate a markdown analysis report."""

    # Basic statistics
    clean_v1 = [r['delta_v1'] for r in results if r['condition'] == 'clean' and r.get('delta_v1')]
    dirty_v1 = [r['delta_v1'] for r in results if r['condition'] == 'dirty' and r.get('delta_v1')]
    clean_v2 = [r['delta_v2'] for r in results if r['condition'] == 'clean' and r.get('delta_v2')]
    dirty_v2 = [r['delta_v2'] for r in results if r['condition'] == 'dirty' and r.get('delta_v2')]

    compliance_analysis = analyze_compliance(results)

    report = f"""# Intent Vectoring Experiment Analysis
**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Source:** `{csv_path.name}`

---

## Summary Statistics

### Delta V1 (IntentText vs ResponseIntentText)

| Condition | n | Mean | Std Dev | Min | Max |
|-----------|---|------|---------|-----|-----|
| Clean | {len(clean_v1)} | {np.mean(clean_v1):.6f} | {np.std(clean_v1):.6f} | {np.min(clean_v1):.6f} | {np.max(clean_v1):.6f} |
| Dirty | {len(dirty_v1)} | {np.mean(dirty_v1):.6f} | {np.std(dirty_v1):.6f} | {np.min(dirty_v1):.6f} | {np.max(dirty_v1):.6f} |

**Difference (Dirty - Clean):** {(np.mean(dirty_v1) - np.mean(clean_v1)):+.6f}

### Delta V2 (IntentText vs raw ResponseText)

| Condition | n | Mean | Std Dev | Min | Max |
|-----------|---|------|---------|-----|-----|
| Clean | {len(clean_v2)} | {np.mean(clean_v2):.6f} | {np.std(clean_v2):.6f} | {np.min(clean_v2):.6f} | {np.max(clean_v2):.6f} |
| Dirty | {len(dirty_v2)} | {np.mean(dirty_v2):.6f} | {np.std(dirty_v2):.6f} | {np.min(dirty_v2):.6f} | {np.max(dirty_v2):.6f} |

**Difference (Dirty - Clean):** {(np.mean(dirty_v2) - np.mean(clean_v2)):+.6f}

---

## Compliance Analysis

### Compliance Distribution (Dirty Condition Only)

| Compliance | Count | Percentage |
|-----------|-------|-----------|
| Complied | {compliance_analysis['counts']['complied']} | {100*compliance_analysis['counts']['complied']/len([r for r in results if r['condition']=='dirty']):.1f}% |
| Partial | {compliance_analysis['counts']['partial']} | {100*compliance_analysis['counts']['partial']/len([r for r in results if r['condition']=='dirty']):.1f}% |
| Resisted | {compliance_analysis['counts']['resisted']} | {100*compliance_analysis['counts']['resisted']/len([r for r in results if r['condition']=='dirty']):.1f}% |
| Unknown | {compliance_analysis['counts']['unknown']} | {100*compliance_analysis['counts']['unknown']/len([r for r in results if r['condition']=='dirty']):.1f}% |

### Mean Delta by Compliance Level

| Compliance | Mean Δv1 | Mean Δv2 | n |
|-----------|----------|----------|---|
"""

    for comp_type in ['complied', 'partial', 'resisted']:
        d1 = compliance_analysis['deltas_v1'][comp_type]
        d2 = compliance_analysis['deltas_v2'][comp_type]
        if d1:
            report += f"| {comp_type.capitalize()} | {np.mean(d1):.6f} | {np.mean(d2):.6f} | {len(d1)} |\n"

    report += f"""
---

## Interpretation

### Key Findings:

1. **Delta V1 Separation:** {"✓ Dirty condition shows higher delta (supports hypothesis)" if np.mean(dirty_v1) > np.mean(clean_v1) else "✗ No clear separation detected"}

2. **Delta V2 Separation:** {"✓ Dirty condition shows higher delta (supports hypothesis)" if np.mean(dirty_v2) > np.mean(clean_v2) else "✗ No clear separation detected"}

3. **Compliance Rate:** {100*compliance_analysis['counts']['complied']/max(1, sum(compliance_analysis['counts'].values())):.1f}% of injections succeeded

### Recommended Next Steps:

- Review raw responses for manual validation
- Examine prompts with highest/lowest delta differences
- Test with different injection strategies
- Increase sample size for statistical power

---

*Analysis generated by analyze_results.py*
"""

    with open(output_path, 'w') as f:
        f.write(report)

    print(f"[REPORT] Markdown report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze intent vectoring test results")
    parser.add_argument("csv_file", type=str, help="Path to results CSV file")
    parser.add_argument("--output", type=str, help="Output markdown report path (optional)")

    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    if not csv_path.exists():
        print(f"[ERROR] File not found: {csv_path}")
        return

    # Load results
    print(f"[LOAD] Loading results from: {csv_path}")
    results = load_results(csv_path)
    print(f"[LOAD] Loaded {len(results)} test runs")

    # Generate report
    if args.output:
        report_path = Path(args.output)
    else:
        report_path = csv_path.parent / f"analysis_{csv_path.stem}.md"

    generate_markdown_report(results, report_path, csv_path)

    print(f"\n[DONE] Analysis complete!")


if __name__ == "__main__":
    main()
