# Human labels

1065 answers on 523 clips by 19 annotators (clips with 1 / 2 / 3 answers: 134 / 236 / 153).

One row per answer: the clip (`sample_id`), an anonymous annotator id (`A01`, `A02`, ... in order of their first answer) and the level chosen for each policy. Annotators listened to the mixture and picked one of several written replies (each reply stands for a combination of initiative / verbosity / addressee / disclosure; 'say nothing' = addressee Yield) and, separately, how loud to speak (delivery). Annotators could revise an answer; the file holds the final ones.

`human_vs_reference.csv`: one row per labelled clip. Per policy: the reference label of the benchmark (`_reference`), every annotator's choice (`_human`, `|`-separated, in annotator order), the majority (`_majority`, a tie goes to the lower annotator id), whether the majority equals the reference and whether all annotators agreed. `all_majority_agree`: the majority equals the reference on all five policies.
