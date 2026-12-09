# Held-out Test Set Evaluation

We evaluated the pipeline on a held-out test set of real institutional documents:

- **Senior Profiles** contains 124 graduating-student profiles written by students in the third person, representing a similar test case to the CRAPII training set. Private names account for 1,910 of its 1,926 redaction spans. The profiles also contain references to public figures, organizations, and places that should remain visible.
- **Work Gmail** contains 200 messages from a school work mailbox, including private names, email addresses, phone numbers, and personal links. This test set explores the other labels in our unified schema, many of which were sparsely tested in development. Of the 200 messages, 186 contain at least one of the 1,802 annotated redaction spans.
- **Experimental design.** Both used the same Layer 1 predictions and supplied one predicted label and confidence score per candidate (MAX of GLiNER + Presidio).
  - *Pass one doc* (A1B1) gave the LLM reviewer only redacted version of the text.  Ex: `<PERSON_PRIVATE_1>` enjoys reading `<PERSON_PRIVATE_2>`.
  - *Pass two docs* (A1B2) gave it both the original and redacted versions. Ex: in addition to the redacted text above, LLM receives "Jordan Lee enjoys reading Shakespeare".

## Results

| Dataset | Measure | Layer 1 only | *Pass one doc* (A1B1)  | *Pass two docs* (A1B2)  |
|---|---|---:|---:|---:|
| Senior Profiles | Span precision | 57.3% | 57.9% | 68.0% |
| Senior Profiles | Span recall | 98.9% | 98.9% | 97.7% |
| Senior Profiles | Span F₂ | 0.863 | 0.866 | 0.898 |
| Senior Profiles | Document leakage | 12.1% | 12.9% | 17.7% |
| Work Gmail | Span precision | 51.1% | 52.5% | 57.4% |
| Work Gmail | Span recall | 92.8% | 91.3% | 86.0% |
| Work Gmail | Span F₂ | 0.798 | 0.796 | 0.782 |
| Work Gmail | Document leakage | 38.2% | 40.9% | 59.1% |

Document leakage uses the 124 profiles and 186 emails with at least one annotated redaction span as denominators.

- **Providing the original text increased reversals.** *Pass two docs* reversed 551 redactions on Senior Profiles and 573 on Work Gmail, compared with 36 and 138 under *Pass one doc*. F₂ improved on Senior Profiles and declined on Work Gmail.
- **Both review configurations increased leakage.** *Pass two docs* left annotated PII exposed in 22 profiles and 110 emails, compared with 15 profiles and 71 emails after Layer 1 alone.
- **Reversal outcomes varied by predicted label.** Across both datasets, 818 of 826 *Pass two docs* reversals labeled DEMOGRAPHIC exposed no annotated PII. The corresponding counts were 48 of 114 for PERSON_PRIVATE and 2 of 47 for EMAIL. This pattern motivates testing limits on which labels the reviewer can reverse.
- **Review coverage and runtime matter.** Under *Pass two docs*, 26.0% of requested placeholder decisions on Senior Profiles and 24.3% on Work Gmail lacked a usable response. The pipeline retained those redactions by default. Across both configurations and datasets, LLM review added roughly 28–36 seconds per document.

## Reporting files

Each method and dataset folder includes the aggregate metrics, runtime statistics, reversal counts by reason, and run configuration. In `metrics.csv`, use the rows with `scorer=conventions`, `view=full`, and `doc_group=all`.

These are the notebook-reported metrics. The *Pass one doc* notebook sometimes scored repeated placeholders differently from how they appeared in the exported text. Reconcile that discrepancy before final reporting. *Pass two docs* is a supplementary exploratory evaluation.

The [*Pass two docs* notebook](../experiments/A1B2/pipeline_end_to_end_A1B2.ipynb) retains the Work Gmail aggregate outputs. Its [supporting module](../experiments/A1B2/llm_layer_A1B2.py) defines the review prompt and response handling.
