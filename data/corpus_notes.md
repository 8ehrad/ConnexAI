# Corpus exploration

The notebook supplies 20 full Lumen knowledge-base articles and 42 standalone utterances. It also contains model outputs for sample retrievals. These are baseline predictions. The notebook has no reference relevance labels, stable IDs or conversation history.

| Intent cluster | Articles and contrasts used in query design |
|---|---|
| Account support | Opening hours, human transfer, callback and formal complaints are distinct even when they share phone or chat vocabulary. |
| Contracts and billing | Early cancellation, temporary pause, plan changes and bill explanation overlap around charges and contract terms. |
| Usage and travel | Domestic fair use, European roaming, World passes and boosters use allowance and data vocabulary with different thresholds and eligibility. |
| Device and account | Voicemail PIN, account PIN, stolen SIM suspension and insurance claims require different next steps. |
| Plans and numbers | Contract Lite and PAYG Bundle Lite reuse a name. PAC direction matters. Family lines and prepaid SIMs invite unsupported assumptions. |
| Network and coverage | The articles provide troubleshooting and checking procedures. They cannot establish live coverage at a customer's address, voucher status or account balances. |

The new variants were written after inspecting these overlaps. Controlled families cover voicemail setup, early termination, pausing and domestic fair use. Look-alike terms and explicit exclusions distinguish hard negatives. Synthetic answerability is a query-level author assessment used for rejection analysis and slices. Jev judges each article independently and can legitimately disagree. Test labels do not select thresholds, dense hybrid candidates or RRF parameters.
