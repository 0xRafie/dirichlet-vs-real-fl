### D. Reliability Measures

After describing the benchmark and the strategies to be evaluated, we now examine how reliably the benchmark identifies an effective strategy for a target institution. Although a benchmark provides an estimate of strategy performance, this estimate may differ from the actual performance at the target institution. Therefore, our evaluation considers not only the performance of each strategy, but also whether the benchmark leads to reliable strategy selection across different evaluation settings.

For a benchmark \(b\), a strategy \(m \in \mathcal{M}\), and a budget \(n\), the benchmark score is defined as the mean balanced accuracy across the held-out clients in benchmark \(b\). The real score, in contrast, represents the balanced accuracy achieved at the target institution. These scores are defined as follows:

\[
S_b(m,n)=\frac{1}{|F_b|}\sum_{f\in F_b}BA(m,n,f),
\tag{2}
\]

\[
R(m,n)=BA(m,n,f_t).
\tag{3}
\]

Here, \(F_b\) denotes the set of held-out clients in benchmark \(b\), while \(f_t\) represents the target institution. The function \(BA(m,n,f)\) denotes the balanced accuracy achieved by strategy \(m\) with budget \(n\) on institution \(f\).

These two scores provide different views of strategy performance. The benchmark score shows how well a strategy performs across the institutions represented in the benchmark, whereas the real score reflects its performance at the target institution. This distinction is important because a strategy that performs well across the benchmark clients may not achieve the same results at the target institution. Comparing these scores therefore helps us understand whether the benchmark provides a reliable basis for selecting a strategy.

Both scores are averaged over the label draws of \(L\). Based on the benchmark score, the benchmark selects the strategy with the highest average performance across the held-out clients. This selected strategy is denoted by \(\hat{m}_b(n)\). In contrast, the oracle strategy, denoted by \(m^\star(n)\), is the strategy that achieves the highest real score at the target institution. The oracle strategy serves as a reference for evaluating benchmark-based selection, following the oracle selection approach of Gulrajani and Lopez-Paz \cite{domainbed}:

\[
\hat{m}_b(n)=
\arg\max_{m\in\mathcal{M}}S_b(m,n),
\tag{4}
\]

\[
m^\star(n)=
\arg\max_{m\in\mathcal{M}}R(m,n).
\tag{5}
\]

The difference between these two strategies shows whether the benchmark selects the same strategy as the one that performs best at the target institution. If the selected strategy differs from the oracle strategy, the benchmark may lead to a loss in performance. This loss is measured using regret, which represents the difference in balanced accuracy between the oracle strategy and the strategy selected by the benchmark. The regret and selection error are defined as follows:

\[
p_b(n)=R(m^\star(n),n)
-R(\hat{m}_b(n),n),
\tag{6}
\]

\[
E_b(n)=\Pr[p_b(n)>\delta].
\tag{7}
\]

The regret \(p_b(n)\) measures the balanced accuracy lost by following the benchmark rather than selecting the oracle strategy. The selection error \(E_b(n)\) represents the probability that this loss exceeds a predefined tolerance \(\delta\). In this study, the tolerance is set to \(\delta=1\) percentage point of balanced accuracy, while \(\delta=0.5\) and \(\delta=2\) are used as sensitivity values. A benchmark is considered reliable at budget \(n\) when the regret remains within the specified tolerance, that is, when \(p_b(n)\leq\delta\).

These measures are estimated across folds, training seeds, and label draws. In addition to regret and selection error, we report the rate at which the selected strategy differs from the oracle strategy, expressed as \(\hat{m}_b(n)\neq m^\star(n)\). We also use Kendall's \(\tau_b(n)\) to compare the rankings of the candidate strategies in \(\mathcal{M}\) based on their benchmark scores \(S_b\) and real scores \(R\). While the selection disagreement rate indicates how often the benchmark chooses a different strategy from the oracle, Kendall's \(\tau_b(n)\) measures how similar the overall strategy rankings are under the two scores.

These selection measures are computed only for budgets \(n\geq10\), because at \(n=0\), only one strategy exists and there is no meaningful comparison between candidate strategies.

Beyond evaluating strategy selection, the benchmark can also help determine how much local data is needed before a local strategy becomes preferable to the global head. This is measured using the crossover budget, defined as the smallest budget at which the best local strategy achieves a higher benchmark score than the global head:

\[
n_b^\star=
\min\left\{
n\in\mathcal{N}:
\max_{m\in\mathcal{M}_{\mathrm{loc}}}
S_b(m,n)>S_b(\mathrm{Global},n)
\right\}.
\tag{8}
\]

Here, \(\mathcal{M}_{\mathrm{loc}}\) contains the Local NCM and Local Head strategies. The crossover budget \(n_b^\star\) indicates the minimum amount of local data required for the best local strategy to outperform the global head under the same benchmark setting. A smaller crossover budget suggests that a local strategy can become more effective with less local data. If no budget in \(\mathcal{N}\) satisfies this condition, the crossover is reported as greater than 250.
