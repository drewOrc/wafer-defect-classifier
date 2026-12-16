# Pattern to process: hypotheses

WM-811K labels the spatial pattern of fail dies, not its cause; the dataset
carries no tool, chamber or process-step data. The table lists process steps
that published papers name as candidate causes for each pattern. They are
hypotheses to check against a fab's own equipment and step history, not
diagnoses.

Every source below was opened and the quoted claim found in its text.
All of them are classification papers that state causes in passing; the
failure-analysis papers some of them cite could not be opened, so no row is
rated High.

Confidence:

- Medium: two or more sources name the same family of process steps.
- Low: sources name different families, or only one source names a step.

| Pattern | Candidate process steps | Sources | Confidence | Disagreement |
|---|---|---|---|---|
| Center | Plasma / RF; thin-film deposition; CMP or liquid pressure; particles; chemical stains | [K26](https://arxiv.org/pdf/2607.00961), [J23](https://pmc.ncbi.nlm.nih.gov/articles/PMC10199043/), [X22](https://www.mdpi.com/2075-1702/10/2/146/htm), [S23](https://pmc.ncbi.nlm.nih.gov/articles/PMC9960339/), [E20](https://arxiv.org/abs/2006.13824) | Low | Five sources, at least four different families |
| Donut | Photoresist residue after cleaning; non-uniform etch; tooling | [K26](https://arxiv.org/pdf/2607.00961), [S23](https://pmc.ncbi.nlm.nih.gov/articles/PMC9960339/), [E20](https://arxiv.org/abs/2006.13824) | Low | Three sources, three families |
| Edge-Loc | Uneven heating: anneal or diffusion; load-lock valve contamination; particles | [K26](https://arxiv.org/pdf/2607.00961), [J23](https://pmc.ncbi.nlm.nih.gov/articles/PMC10199043/), [S23](https://pmc.ncbi.nlm.nih.gov/articles/PMC9960339/) | Medium | Two name thermal steps, one names particles |
| Edge-Ring | Temperature control in RTP or anneal | [K26](https://arxiv.org/pdf/2607.00961), [X22](https://www.mdpi.com/2075-1702/10/2/146/htm) | Medium | Edge deposition or etch is also proposed, but only in a single-author preprint without a citation ([N25](https://arxiv.org/pdf/2512.11977)) |
| Loc | Vacuum pressure: slit-valve leak, pump, vibration; particles | [K26](https://arxiv.org/pdf/2607.00961), [S23](https://pmc.ncbi.nlm.nih.gov/articles/PMC9960339/) | Low | Two sources, two families (vibration releasing particles would link them, but neither source says so) |
| Near-full | Photoresist rupture in plasma ion implant; an early process step | [K26](https://arxiv.org/pdf/2607.00961), [S23](https://pmc.ncbi.nlm.nih.gov/articles/PMC9960339/) | Low | One names a step; the other only says "the initial process" |
| Random | Abnormal vacuum, gas or fluid; an early process step | [K26](https://arxiv.org/pdf/2607.00961), [S23](https://pmc.ncbi.nlm.nih.gov/articles/PMC9960339/) | Low | Same as Near-full |
| Scratch | Mechanical contact: transfer robots, handling, moving, cutting, CMP | [K26](https://arxiv.org/pdf/2607.00961), [X22](https://www.mdpi.com/2075-1702/10/2/146/htm) | Medium | None found |

## Sources

- **K26**: Kim, Im, Baitha and Kim, arXiv:2607.00961 (2026), Table 1,
  "Adapted from Shin et al. (2024)". The original, Shin, Kim and Lee,
  Expert Systems with Applications 255:125378 (2024),
  [doi:10.1016/j.eswa.2024.125378](https://doi.org/10.1016/j.eswa.2024.125378),
  could not be opened, so the table is quoted second-hand.
- **J23**: Jeong et al., Scientific Reports 13:8127 (2023). Its Center
  claim cites Hansen and Thyregod, Microelectronics Reliability 38 (1998),
  which could not be opened.
- **X22**: Xu, Yu and Essaf, Machines 10(2):146 (2022). No citation for
  the claims.
- **S23**: Shin and Yoo, Sensors 23(4):1926 (2023). No citation for the
  claims.
- **E20**: Ezzat, Liu, Hochbaum and Ding, arXiv:2006.13824. Its Donut claim
  cites a failure-analysis case, Neo et al., Microelectronics Reliability
  76-77 (2017), [doi:10.1016/j.microrel.2017.07.036](https://doi.org/10.1016/j.microrel.2017.07.036),
  which could not be opened beyond its title.
- **N25**: Nath, arXiv:2512.11977. Single author, no citation; listed only
  for the Edge-Ring disagreement.

Not used: Hansen, Nair and Friedman, Technometrics (1997), whose abstract
says only that clustered defects "can be traced to individual machines or
to a series of process steps"; Wu, Jang and Chen (2015) and Nakazawa and
Kulkarni (2018), whose abstracts name no causes; vendor blogs.

## How this would be checked

A pattern call narrows the search; the cause comes from data WM-811K does
not have. For a lot flagged with a pattern, the next step is to look up which
tools and chambers its wafers passed through at the candidate steps and
whether other lots sharing that tool show the same pattern. With this
model, that is only worth starting from the classes it finds best: the final
model's test F1 is above 0.6 for Donut, Edge-Loc, Edge-Ring, Near-full and
Random, and below it for Center, Loc and Scratch (README, final model table).
