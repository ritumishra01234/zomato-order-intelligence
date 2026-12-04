# Part D — Support assistant

Offline deterministic fallback: TF-IDF cosine retrieval and policy-text extractive response; no external API or key.
## Retrieval results
| Question | Dense expected rank |
|---|---:|
| I never received the paneer roll I paid for, can I get compensated? | 8 |
| How long until my cancelled order's money comes back? | 3 |
| The restaurant already started cooking and I cancelled, what do I get back? | 1 |
| My food came 40 minutes later than promised, do I get anything? | 1 |
| The delivery partner is not picking up calls | miss |
| UPI debited my bank but there is no order in the app | 1 |
| Can I pay cash for a 4,500 rupee party order? | 2 |
| I want all my personal data erased | miss |
| How can I change the mobile number linked to my profile? | 1 |
| The dal was spoiled, until when can I complain? | miss |
| I am allergic to peanuts, can the kitchen be told? | 2 |
| I have two coupon codes, can both be applied to one order? | 1 |
| What does ZPOL-GC-04 say? | 1 |
| Which form is used for ZF-330 disputes? | 1 |
| On which weekday do partners receive payouts? | 2 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | 1 |

Hit Rate@3={hr:.3f}; MRR={mrr:.3f}.

## Guardrails
Input injection is blocked before retrieval; output guard masks email, mobile and card-like strings and removes non-allow-listed links.
## Out-of-scope threshold
Threshold selection should be evaluated on the provided golden set and eight authored OOS questions; default operational threshold is 0.25.