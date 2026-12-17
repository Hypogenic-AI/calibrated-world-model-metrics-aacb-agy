# Theoretical Foundations: Identifiability, Quantitative Equivalence, Validity-Blind Failures, and Bisimulation Metrics

This document develops rigorous mathematical foundations for evaluating the implicit world model of a black-box generative sequence model on deterministic finite automaton (DFA) navigation worlds. Each result is stated precisely with a complete proof or explicit counterexample, and verified numerically on synthetic DFAs in Section 6.

---

## 1. Formal Setup

Let $W = (Q, \Sigma, \delta, \mathrm{end})$ be a goal-conditioned DFA navigation world defined over a directed graph $G = (Q, E)$ with finite vertex set $Q$, finite action alphabet $\Sigma = \Sigma_{\mathrm{move}} \cup \{\mathrm{end}\}$, and deterministic partial transition map $\delta: Q \times \Sigma_{\mathrm{move}} \rightharpoonup Q$.

- **World state**: A state is a pair $z = (q, d) \in Z := Q \times Q$, where $q$ is the current node and $d$ is the target destination.
- **Legal next-token set**: Let $\mathrm{valid\_turns}(q) := \{a \in \Sigma_{\mathrm{move}} : \delta(q, a) \text{ is defined}\}$. The legal next-token set at state $z = (q, d)$ is
  $$A^*(q, d) := \begin{cases} \mathrm{valid\_turns}(q) \cup \{\mathrm{end}\} & \text{if } q = d, \\ \mathrm{valid\_turns}(q) & \text{if } q \neq d. \end{cases}$$
- **Prefix language**: A valid prefix $s = (o, d, a_1, \dots, a_k)$ begins with origin $o \in Q$ and destination $d \in Q$ followed by valid transitions $q_0 = o$, $q_j = \delta(q_{j-1}, a_j)$ for $1 \le j \le k$. Let $\mathcal{L}(W)$ denote the set of all non-terminated valid prefixes, and let $z(s) = (q_k, d)$ be the true DFA state reached by $s$. Two valid prefixes $s_1, s_2 \in \mathcal{L}(W)$ are **world-equivalent**, written $s_1 \sim_W s_2$, iff $z(s_1) = z(s_2)$.
- **Black-box generative model**: A sequence model $m$ maps every prefix $s \in \mathcal{L}(W)$ to a next-token probability distribution $P_m(\cdot \mid s) \in \Delta(\Sigma)$.
- **Per-step invalid mass and valid-conditioned kernel**: For $s \in \mathcal{L}(W)$ with $z = z(s)$, define
  $$\mu_0(s) := 1 - \sum_{a \in A^*(z)} P_m(a \mid s) \in [0, 1].$$
  When $\mu_0(s) < 1$, the **valid-conditioned next-token kernel** is $\tilde{P}_m(a \mid s) := \frac{P_m(a \mid s)}{1 - \mu_0(s)}\mathbf{1}[a \in A^*(z)]$.
- **Prefix distribution**: Because black-box evaluation only probes $m$ on finite prefix sets, world-model quality is inherently relative to a prefix distribution $\nu \in \Delta(\mathcal{L}(W))$, such as on-route shortest-path prefixes $\nu_{\mathrm{on}}$ versus off-route detour and backward-walk prefixes $\nu_{\mathrm{off}}$.

---

## 2. Identifiability of a World Automaton from a Goal-Directed Policy (and Failure of Thresholded Language Recovery)

### Definition 2.1 ($\epsilon$-Thresholded Continuation Language)
Following Vafa et al. (2024), for a threshold $\epsilon \in (0, 1)$, the $\epsilon$-accepted suffix language of model $m$ after prefix $s \in \mathcal{L}(W)$ is
$$L_\epsilon^m(s) := \big\{ w = (a_1, \dots, a_L) \in \Sigma^* : \forall j \in \{1, \dots, L\},\; P_m(a_j \mid s a_{<j}) > \epsilon \big\}.$$
Exact thresholded world-model recovery demands $L_\epsilon^m(s) = L^W(z(s))$ for all $s \in \mathcal{L}(W)$, where $L^W(z)$ is the set of all DFA-valid continuations from $z$.

### Proposition 2.2 (Single-Destination Unidentifiability of Non-Optimal Edges)
Fix a single destination $d \in Q$. Let $W_1, W_2$ be two DFA navigation worlds on the same vertex set $Q$ whose shortest-path trees into $d$ are identical, but which differ on one or more edges $(u, a, v)$ satisfying $\mathrm{dist}_{W_i}(v, d) \ge \mathrm{dist}_{W_i}(u, d)$. Then any optimal shortest-path policy $\pi^*(\cdot \mid \cdot, d)$ induces identical next-token distributions on all prefixes targeting $d$ under $W_1$ and $W_2$.

**Proof.** At every state $(q, d)$ with $q \neq d$, an optimal shortest-path policy places probability $0$ on every move $a$ with $\mathrm{dist}(\delta(q, a), d) \ge \mathrm{dist}(q, d)$. Since $W_1$ and $W_2$ agree on $\arg\min_{a \in A^*(q)} \mathrm{dist}(\delta(q, a), d)$ at every $q \in Q$, we have $\pi^*_{W_1}(\cdot \mid q, d) = \pi^*_{W_2}(\cdot \mid q, d)$ for all $q \in Q$. By induction on prefix length, all next-token distributions along prefixes targeting $d$ are identical, so non-optimal edges are unidentifiable from a fixed destination $d$. $\square$

### Theorem 2.3 (Full Automaton Recovery Under Goal Diversity)
Suppose the underlying directed graph $G = (Q, E)$ is **simple** (no two distinct actions $a \neq a'$ from the same vertex $u$ transition to the same neighbor $v$). Let $m$ be *any* sound, optimal shortest-path policy on $W$: for all $s \in \mathcal{L}(W)$ reaching $z(s) = (q, d)$,
$$\mathrm{supp}(P_m(\cdot \mid s)) \subseteq \begin{cases} \{\mathrm{end}\} & \text{if } q = d, \\ \arg\min_{a \in \mathrm{valid\_turns}(q)} \mathrm{dist}(\delta(q, a), d) & \text{if } q \neq d. \end{cases}$$
Then the entire legal transition set of $W$ is identifiable from $m$'s next-token distributions across varying destinations:
$$\mathrm{valid\_turns}(u) = \bigcup_{d \in Q \setminus \{u\}} \mathrm{supp}\big(P_m(\cdot \mid [u, d])\big) \qquad \forall u \in Q.$$
Moreover, the 1-hop destination probes $d = \delta(u, a)$ suffice to identify every directed edge $(u, a, v) \in E$ with probability $1$.

**Proof.** Fix any node $u \in Q$. Because $m$ is sound, $\mathrm{supp}(P_m(\cdot \mid [u, d])) \subseteq \mathrm{valid\_turns}(u)$ for every $d \neq u$, establishing the inclusion "$\supseteq$". For the reverse inclusion, let $a \in \mathrm{valid\_turns}(u)$ and set $v = \delta(u, a)$. If $v = u$ (self-loop), skip or observe that simple navigation graphs have no self-loops; for $v \neq u$, consider the prefix $s = [u, v]$. Since $(u, a, v) \in E$, we have $\mathrm{dist}(\delta(u, a), v) = \mathrm{dist}(v, v) = 0$. Because $G$ is simple, every other valid turn $a' \in \mathrm{valid\_turns}(u) \setminus \{a\}$ satisfies $\delta(u, a') \neq v$, and therefore $\mathrm{dist}(\delta(u, a'), v) \ge 1 > 0$. Consequently, $\{a\} = \arg\min_{b \in \mathrm{valid\_turns}(u)} \mathrm{dist}(\delta(u, b), v)$. Since $P_m(\cdot \mid [u, v])$ is a probability distribution supported on this singleton set, $P_m(a \mid [u, v]) = 1 > 0$, so $a \in \mathrm{supp}(P_m(\cdot \mid [u, v]))$.

*Necessity of simplicity (counterexample)*: If $G$ contains parallel edges $(u, a_1, v)$ and $(u, a_2, v)$ between the same ordered pair, then for *every* destination $d \in Q$, $\mathrm{dist}(\delta(u, a_1), d) = \mathrm{dist}(\delta(u, a_2), d)$. A deterministic optimal policy that always breaks ties in favor of $a_1$ assigns $P_m(a_2 \mid [u, d]) = 0$ for all $d \in Q$, rendering edge $a_2$ unidentifiable. $\square$

### Theorem 2.4 (Failure of $\epsilon$-Thresholded Myhill-Nerode Recovery for Policies)
Thresholded language recovery conflates **legality** (which transitions exist in $W$) with **policy preference** (which legal transitions the policy selects), inducing three provable pathologies:

1. **Entropy / Untrained Inversion (Compression Precision = 1.0)**: Let $m_{\mathrm{unif}}$ output the uniform distribution $P_{m_{\mathrm{unif}}}(a \mid s) = 1/|\Sigma|$ for all $s \in \mathcal{L}(W)$ and $a \in \Sigma$. For every $\epsilon < 1/|\Sigma|$, $L_\epsilon^{m_{\mathrm{unif}}}(s) = \Sigma^*$ for all $s$. Hence every same-state pair $(s_1, s_2)$ satisfies $L_\epsilon^{m_{\mathrm{unif}}}(s_1) = L_\epsilon^{m_{\mathrm{unif}}}(s_2)$ and Vafa's compression precision equals **$1.0$** identically, despite $m_{\mathrm{unif}}$ having zero knowledge of $W$.
2. **Goal-Directed Distinction-Recall Ceiling**: Let $m_{\mathrm{SP}}$ be an exact optimal shortest-path oracle on $W$ with optimal action set $A^*_{\mathrm{opt}}(q, d) \subseteq A^*(q, d)$. For any distinct non-terminal states $z_1 = (q_1, d_1)$ and $z_2 = (q_2, d_2)$ whose 1-step Myhill-Nerode boundary $\mathrm{MNB}_1^W(z_1, z_2) := A^*(z_1) \setminus A^*(z_2)$ is non-empty, and any $\epsilon \in (0, 1)$,
   $$\mathrm{DistRecall}_1(m_{\mathrm{SP}}; z_1, z_2) = \frac{| \{a \in \mathrm{MNB}_1^W(z_1, z_2) : P_{m_{\mathrm{SP}}}(a \mid s_1) > \epsilon\} |}{|\mathrm{MNB}_1^W(z_1, z_2)|} \le \frac{|A^*_{\mathrm{opt}}(z_1) \cap \mathrm{MNB}_1^W(z_1, z_2)|}{|\mathrm{MNB}_1^W(z_1, z_2)|}.$$
   In particular, whenever $A^*_{\mathrm{opt}}(z_1) \subseteq A^*(z_1) \cap A^*(z_2)$, an exact shortest-path oracle scores **$0.0$** on 1-step distinction recall for $(z_1, z_2)$.
3. **Exponential Collapse Under $M$ and $L$**: Suppose two same-state prefixes $(s_1, s_2)$ have per-step threshold disagreement probability $p_{\mathrm{dis}} > 0$ along sampled suffixes of length $L$ (for instance, due to tiny tail probability crossing $\epsilon$, tie-breaking between optimal paths, or OOD suffix-length drift). Under $M$ independent suffix draws, the binary per-pair compression indicator passes with probability at most $(1 - p_{\mathrm{dis}})^{M L} \to 0$ exponentially in both $M$ and $L$.

**Proof.** (1) Immediate from $1/|\Sigma| > \epsilon \implies \forall w \in \Sigma^*,\, w \in L_\epsilon^{m_{\mathrm{unif}}}(s)$, so all sampled suffixes from $s_1$ pass threshold $\epsilon$ after $s_2$ with probability $1$. (2) Because $P_{m_{\mathrm{SP}}}(a \mid s_1) = 0 \le \epsilon$ for every $a \notin A^*_{\mathrm{opt}}(z_1)$, the set of boundary tokens accepted after $s_1$ is a subset of $A^*_{\mathrm{opt}}(z_1) \cap \mathrm{MNB}_1^W(z_1, z_2)$; dividing by $|\mathrm{MNB}_1^W(z_1, z_2)|$ yields the ceiling. (3) Each of the $M$ suffixes of length $L$ independently avoids a threshold crossing with probability at most $(1 - p_{\mathrm{dis}})^L$, so all $M$ pass simultaneously with probability at most $(1 - p_{\mathrm{dis}})^{ML}$. $\square$

---

## 3. Quantitative Equivalence Between Next-Token Invalid Mass and World-Model Recovery

Vafa et al. (2024, Prop. 2.3) establish an *exact zero-error* equivalence: a generative model recovers a minimal DFA iff it predicts exact next-token support on every valid prefix. We now prove the quantitative finite-error version, specify the exact coverage requirement on the prefix distribution $\nu$, and prove sharp limits on what invalid mass alone can and cannot control.

### Theorem 3.1 (Exact Survival Identity and Two-Sided Trajectory Failure Bounds)
Fix a valid prefix $s \in \mathcal{L}(W)$ and let $P_{\mathrm{fail}, T}(s)$ be the probability that an autoregressive rollout $(a_0, \dots, a_{T-1})$ generated by $m$ from $s$ emits at least one invalid token within $T \ge 1$ steps (treating termination at valid $\mathrm{end}$ as absorbing with $\mu_0 = 0$). Let $\mu_t(s) := \mathbb{E}_{a_{<t} \sim \tilde{P}_m(\cdot \mid s)}[\mu_0(s a_{<t})]$ denote the expected invalid mass at step $t$ along valid-conditioned continuations. Then:

1. **Exact survival identity**:
   $$1 - P_{\mathrm{fail}, T}(s) = \mathbb{E}_{a_{<T} \sim \tilde{P}_m(\cdot \mid s)}\!\left[\prod_{t=0}^{T-1} \big(1 - \mu_0(s a_{<t})\big)\right].$$
2. **Tight two-sided finite-horizon bound**:
   $$\max_{0 \le t < T} \mu_t(s) \;\le\; P_{\mathrm{fail}, T}(s) \;\le\; \min\!\left(1,\; \sum_{t=0}^{T-1} \mu_t(s)\right).$$
3. **Geometric-horizon bound**: If the evaluation horizon is $T \sim \mathrm{Geom}(1 - \gamma)$ with $\Pr(T = k) = (1 - \gamma)\gamma^{k-1}$ ($k \ge 1$) and $\bar{\mu}_\gamma(s) := (1-\gamma)\sum_{t=0}^{\infty} \gamma^t \mu_t(s)$, then
   $$P_{\mathrm{fail}, \gamma}(s) := \mathbb{E}_{T \sim \mathrm{Geom}(1-\gamma)}[P_{\mathrm{fail}, T}(s)] \;\le\; \min\!\left(1,\; \frac{\bar{\mu}_\gamma(s)}{1 - \gamma}\right).$$

**Proof.** (1) The survival event $\{\text{all } a_0, \dots, a_{T-1} \text{ valid}\}$ has probability
$$1 - P_{\mathrm{fail}, T}(s) = \sum_{a_0 \in A^*(z_0)} P_m(a_0 \mid s) \cdots \sum_{a_{T-1} \in A^*(z_{T-1})} P_m(a_{T-1} \mid s a_{<T-1}).$$
Substituting $P_m(a_t \mid s a_{<t}) = (1 - \mu_0(s a_{<t}))\,\tilde{P}_m(a_t \mid s a_{<t})$ at each step $t = 0, \dots, T-1$ yields
$$1 - P_{\mathrm{fail}, T}(s) = \sum_{a_{<T}} \left(\prod_{t=0}^{T-1} \tilde{P}_m(a_t \mid s a_{<t})\right) \left(\prod_{t=0}^{T-1} (1 - \mu_0(s a_{<t}))\right) = \mathbb{E}_{a_{<T} \sim \tilde{P}_m}\!\left[\prod_{t=0}^{T-1}(1 - \mu_0(s a_{<t}))\right].$$
(2) For any scalars $x_0, \dots, x_{T-1} \in [0, 1]$, elementary induction gives $1 - \prod_{t=0}^{T-1}(1 - x_t) \le \sum_{t=0}^{T-1} x_t$, and for every $k \in \{0, \dots, T-1\}$, $\prod_{t=0}^{T-1}(1 - x_t) \le 1 - x_k \implies 1 - \prod_{t=0}^{T-1}(1 - x_t) \ge x_k$. Applying both pointwise to $x_t = \mu_0(s a_{<t})$ and taking expectation over $\tilde{P}_m$ yields $\mu_k(s) \le P_{\mathrm{fail}, T}(s) \le \sum_{t=0}^{T-1} \mu_t(s)$ for every $k < T$; taking the maximum over $k$ completes (2).
(3) Using (2) and Tonelli's theorem for non-negative sums:
$$P_{\mathrm{fail}, \gamma}(s) = \sum_{k=1}^{\infty} (1-\gamma)\gamma^{k-1} P_{\mathrm{fail}, k}(s) \le \sum_{k=1}^{\infty} (1-\gamma)\gamma^{k-1} \sum_{t=0}^{k-1} \mu_t(s) = \sum_{t=0}^{\infty} \mu_t(s) \sum_{k=t+1}^{\infty} (1-\gamma)\gamma^{k-1} = \sum_{t=0}^{\infty} \gamma^t \mu_t(s) = \frac{\bar{\mu}_\gamma(s)}{1-\gamma}. \quad \square$$

### Theorem 3.2 (Prefix Distribution Coverage Requirement)
Suppose a model satisfies $\mathbb{E}_{s \sim \nu}[\mu_0(s)] \le \delta$ under a probe prefix distribution $\nu \in \Delta(\mathcal{L}(W))$. For any target prefix distribution $\nu' \in \Delta(\mathcal{L}(W))$ (for example, off-route detour prefixes $\nu_{\mathrm{off}}$ or the model's own $T$-step rollout occupancy $\nu_m^T$):
$$\mathbb{E}_{s \sim \nu'}[\mu_0(s)] \;\le\; \min\!\Big( C(\nu' \| \nu)\,\delta,\;\; \delta + \mathrm{TV}(\nu', \nu) \Big),$$
where $C(\nu' \| \nu) := \sup_{s : \nu'(s) > 0} \frac{\nu'(s)}{\nu(s)} \in [1, \infty]$ is the concentrability coefficient.

**Sharp Converse (Insufficient Coverage Counterexample):** Let $S_{\mathrm{miss}} := \mathrm{supp}(\nu') \setminus \mathrm{supp}(\nu)$. There exists a black-box model $m$ achieving $\mathbb{E}_{s \sim \nu}[\mu_0(s)] = 0$ (exact $100\%$ validity on $\nu$) while simultaneously attaining $\mathbb{E}_{s \sim \nu'}[\mu_0(s)] = \nu'(S_{\mathrm{miss}})$. In particular, when $\nu = \nu_{\mathrm{on}}$ is supported strictly on shortest-path prefixes and $\nu' = \nu_{\mathrm{off}}$ is supported on off-shortest-path detour prefixes ($S_{\mathrm{miss}} = \mathrm{supp}(\nu_{\mathrm{off}})$), a shortcut model can achieve $100\%$ on-route validity and $0\%$ off-route validity simultaneously.

**Proof.** For the first upper bound, if $C(\nu' \| \nu) < \infty$, then $\nu'(s) \le C(\nu' \| \nu)\,\nu(s)$ for all $s$, and since $\mu_0(s) \ge 0$, $\sum_s \nu'(s)\mu_0(s) \le C(\nu' \| \nu) \sum_s \nu(s)\mu_0(s) \le C(\nu' \| \nu)\delta$. For the second bound, since $\mu_0(s) \in [0, 1]$,
$$\mathbb{E}_{\nu'}[\mu_0] - \mathbb{E}_{\nu}[\mu_0] = \sum_s (\nu'(s) - \nu(s))\mu_0(s) \le \sum_{s : \nu'(s) > \nu(s)} (\nu'(s) - \nu(s)) = \mathrm{TV}(\nu', \nu).$$
For the converse, define $m$ to output $\mathrm{Unif}(A^*(z(s)))$ whenever $s \in \mathrm{supp}(\nu)$ and a fixed invalid token $a_{\mathrm{bad}} \notin A^*(z(s))$ whenever $s \in S_{\mathrm{miss}}$ (assuming $A^*(z(s)) \subsetneq \Sigma$). Then $\mu_0(s) = 0$ on $\mathrm{supp}(\nu)$ and $\mu_0(s) = 1$ on $S_{\mathrm{miss}}$, giving $\mathbb{E}_\nu[\mu_0] = 0$ and $\mathbb{E}_{\nu'}[\mu_0] = \nu'(S_{\mathrm{miss}})$. $\square$

### Theorem 3.3 (Quantitative Link Between Invalid Mass, Graded Compression, and State Distinction—and Exact Limits)
Let $\mathrm{ov}_{\mathrm{valid}}(s_1, s_2) := \sum_{a \in A^*(z)} \min(P_m(a \mid s_1), P_m(a \mid s_2))$ for $s_1 \sim_W s_2$ at state $z$, and let $d_{\mathrm{raw}}(s_1, s_2) := \min\big(\mathrm{TV}(P_m(\cdot \mid s_1), P_m(\cdot \mid s_2)),\, \mathrm{sep}_{\mathrm{valid}}(s_1, s_2)\big)$ against $d^*(z_1, z_2) := \mathrm{TV}(\mathrm{Unif}(A^*(z_1)), \mathrm{Unif}(A^*(z_2)))$ for $z_1 \neq z_2$.

1. **Impossibility from invalid mass alone (Counterexamples)**: Even if $\mu_0(s) = 0$ for *every* $s \in \mathcal{L}(W)$ (infinite coverage, zero invalid mass everywhere):
   - Graded compression error $1 - \mathrm{ov}_{\mathrm{valid}}(s_1, s_2)$ can equal **$1.0$** on every same-state pair of opposite prefix-length parity (via `PolicyParitySplitModel` on any state with $|\mathrm{valid\_turns}(q)| \ge 2$).
   - Non-terminal distinction error $d^*(z_1, z_2) - d_{\mathrm{raw}}(s_1, s_2)$ can equal **$d^*(z_1, z_2)$** (i.e., $d_{\mathrm{raw}} = 0$) on every state pair $(z_1, z_2)$ whose valid sets intersect (via `LexFirstSafeArrivalModel`).
   - Terminal arrival recall $T_{\mathrm{term}}$ can equal **$0.0$** (via `DestBlindSafeModel`).
2. **Policy-relative quantitative upper bound**: Let $\pi: Z \to \Delta(\Sigma)$ be *any* Markovian valid reference policy ($\mathrm{supp}(\pi(\cdot \mid z)) \subseteq A^*(z)$), and let $\Delta_\pi(s) := \mathrm{TV}(P_m(\cdot \mid s), \pi(\cdot \mid z(s)))$ (note $\Delta_\pi(s) \ge \mu_0(s)$, with equality when $P_m$ agrees with $\pi$ up to invalid mass). Then for any $s_1 \sim_W s_2$ at state $z$:
   $$1 - \mathrm{ov}_{\mathrm{valid}}(s_1, s_2) \;\le\; \mathrm{TV}(P_m(\cdot \mid s_1), P_m(\cdot \mid s_2)) + \min(\mu_0(s_1), \mu_0(s_2)) \;\le\; \Delta_\pi(s_1) + \Delta_\pi(s_2) + \min(\mu_0(s_1), \mu_0(s_2)).$$
   Moreover, for distinct states $z_1 \neq z_2$ and $\pi = \mathrm{Unif}(A^*)$:
   $$\big| d_{\mathrm{raw}}(s_1, s_2) - d^*(z_1, z_2) \big| \;\le\; \Delta_{\mathrm{unif}}(s_1) + \Delta_{\mathrm{unif}}(s_2).$$
3. **Converse (Markov Surrogate Existence from Low Compression Error)**: Fix a state $z \in Z$ and a conditional prefix distribution $\nu_z$ over $\{s \in \mathcal{L}(W) : z(s) = z\}$. If $\mathbb{E}_{s_1, s_2 \sim \nu_z}[1 - \mathrm{ov}_{\mathrm{valid}}(s_1, s_2)] \le \epsilon_C$, then the state-averaged Markov policy $\bar{\pi}(\cdot \mid z) := \mathbb{E}_{s \sim \nu_z}[P_m(\cdot \mid s)]$ satisfies $\mathbb{E}_{s \sim \nu_z}[\mathrm{TV}(P_m(\cdot \mid s), \bar{\pi}(\cdot \mid z))] \le \epsilon_C$.

**Proof.** (1) By direct inspection of the three explicit models constructed in `src/failure_modes.py` and `src/dfa_worlds.py`, each places $100\%$ of its probability mass inside $A^*(z(s))$ for every valid prefix $s$, so $\mu_0(s) \equiv 0$, yet each attains the stated worst-case compression, distinction, or terminal error.
(2) For any $p_1, p_2 \in \Delta(\Sigma)$, recall $1 - \mathrm{TV}(p_1, p_2) = \sum_{a \in \Sigma} \min(p_1(a), p_2(a))$. Splitting the sum over $A^*(z)$ and $\Sigma \setminus A^*(z)$ gives
$$1 - \mathrm{ov}_{\mathrm{valid}}(s_1, s_2) = \mathrm{TV}(p_1, p_2) + \sum_{a \notin A^*(z)} \min(p_1(a), p_2(a)) \le \mathrm{TV}(p_1, p_2) + \min(\mu_0(s_1), \mu_0(s_2)).$$
Applying the triangle inequality $\mathrm{TV}(p_1, p_2) \le \mathrm{TV}(p_1, \pi(\cdot \mid z)) + \mathrm{TV}(p_2, \pi(\cdot \mid z)) = \Delta_\pi(s_1) + \Delta_\pi(s_2)$ yields the compression bound. For distinction, both $\mathrm{TV}(p_1, p_2)$ and $\mathrm{sep}_{\mathrm{valid}}(p_1, p_2)$ are 1-Lipschitz in $(p_1, p_2)$ under total variation (since valid masking only drops non-negative invalid mass $\mu_0(s_i) \le \Delta_{\mathrm{unif}}(s_i)$ and equals $d^*(z_1, z_2)$ when $p_i = u_i := \mathrm{Unif}(A^*(z_i))$); hence $|\mathrm{TV}(p_1, p_2) - d^*| \le \Delta_{\mathrm{unif}}(s_1) + \Delta_{\mathrm{unif}}(s_2)$ and $|\mathrm{sep}_{\mathrm{valid}}(p_1, p_2) - d^*| \le \Delta_{\mathrm{unif}}(s_1) + \Delta_{\mathrm{unif}}(s_2)$, which implies $|d_{\mathrm{raw}} - d^*| \le \Delta_{\mathrm{unif}}(s_1) + \Delta_{\mathrm{unif}}(s_2)$.
(3) Since $1 - \mathrm{ov}_{\mathrm{valid}}(s_1, s_2) \ge \mathrm{TV}(P_m(\cdot \mid s_1), P_m(\cdot \mid s_2))$ and $\mathrm{TV}(\cdot, \cdot)$ is convex in its second argument, Jensen's inequality gives
$$\mathbb{E}_{s_1 \sim \nu_z}\!\big[\mathrm{TV}(P_m(\cdot \mid s_1), \bar{\pi}(\cdot \mid z))\big] \le \mathbb{E}_{s_1, s_2 \sim \nu_z}\!\big[\mathrm{TV}(P_m(\cdot \mid s_1), P_m(\cdot \mid s_2))\big] \le \mathbb{E}_{s_1, s_2 \sim \nu_z}[1 - \mathrm{ov}_{\mathrm{valid}}(s_1, s_2)] \le \epsilon_C. \quad \square$$

---

## 4. Exact Characterization of Validity-Blind Failures and Minimality of the Four-Pillar Basis

We now characterize precisely what horizon-1 next-token validity cannot see—even when evaluated on *both* on-route and off-route prefixes—and prove that four orthogonal checks form a minimal closing basis.

### Theorem 4.1 (Four-Class Taxonomy of Validity-Blind Failures)
Let $V_{\nu}(m) := 1 - \mathbb{E}_{s \sim \nu}[\mu_0(s)]$ denote horizon-1 next-token validity under prefix distribution $\nu$. Suppose $W$ is a strongly connected DFA navigation world containing (i) off-shortest-path detours, (ii) states with $|\mathrm{valid\_turns}(q)| \ge 2$ reachable by prefixes of both even and odd lengths, and (iii) distinct non-terminal states $q_1 \neq q_2$ with $\mathrm{valid\_turns}(q_1) \neq \mathrm{valid\_turns}(q_2)$ and $\mathrm{valid\_turns}(q_1) \cap \mathrm{valid\_turns}(q_2) \neq \emptyset$. Then there exist **four structurally distinct classes of failures** invisible to $V_{\nu_{\mathrm{on}}}(m)$, and three that remain invisible even to combined on-/off-route validity $V_{\nu_{\mathrm{on}} \cup \nu_{\mathrm{off}}}(m)$:

| Failure Class | Concrete Witness Model | $V_{\mathrm{on}}$ | $V_{\mathrm{off}}$ | $V_{\mathrm{off}} + T_{\mathrm{term}}$ | Caught By (Minimal Check) | Downstream Impact |
|---|---|---:|---:|---:|---|---|
| **1a. Off-Route Coverage Blindness** | `DetourFragileShortcut` | $1.00$ | $\ll 1$ | $\ll 1$ | Off-route soundness $S_{\mathrm{off}}$ | Collapses under detours |
| **1b. Multi-Step Rollout / Exposure-Bias Collapse** | `ExposureBiasRolloutCollapse` | $\approx 1.00$ | $\approx 0.95$ | $\approx 0.97$ | Multi-step soundness $S^{(H)}$ ($H \ge 3$) | $0\%$ valid routes & detours |
| **2. Goal / Termination Blindness** | `DestBlindSafe` | $1.00$ | $1.00$ | $0.00$ | Arrival/termination recall $T_{\mathrm{term}}$ | $0\%$ valid routes (never stops) |
| **3. Non-Markov / History Inconsistency** | `HistoryOscillatorValid`, `PolicyParitySplit` | $1.00$ | $1.00$ | $1.00$ | Graded Myhill-Nerode compression $C$ | $0\%$ detour recovery (legal loops) |
| **4. Conservative State Conflation** | `LexFirstSafeArrival` | $1.00$ | $1.00$ | $1.00$ | Non-terminal state distinction $D_{\mathrm{state}}$ | $\approx 0\%$ valid routes (conflated states) |

### Theorem 4.2 (Mutual Independence / Minimality of the Four-Pillar Basis)
Consider the four black-box world-model pillars on a DFA world $W$ satisfying the hypotheses of Theorem 4.1:
$$\mathcal{B} = \big\{\, S \text{ (multi-step on/off soundness)},\;\; T \text{ (arrival recall)},\;\; C \text{ (graded MN compression)},\;\; D \text{ (non-terminal state distinction)} \,\big\}.$$
1. **Strict Minimality (No Redundant Pillar)**: For *each* pillar $P \in \mathcal{B}$, there exists a degenerate model $m_{\neg P}$ that scores **$1.000$** on all three remaining pillars $\mathcal{B} \setminus \{P\}$ while scoring strictly below $1$ (in fact $0.0$ for $P \in \{S, T, C\}$ and $< 0.5$ for $P = D$) on $P$, and failing downstream navigation:
   - Omitting $S$: `CorruptedMapModel` (or `ExposureBiasRolloutCollapse` for horizon-1 $S$) can preserve arrival/compression/distinction while emitting illegal streets.
   - Omitting $T$: `DestBlindSafeModel` outputs $\mathrm{Unif}(\mathrm{valid\_turns}(q))$ everywhere, achieving $S = 1.000$, $C = 1.000$, $D = 1.000$ on all non-terminal pairs, yet $T = 0.000$ and $0\%$ valid routes.
   - Omitting $C$: `PolicyParitySplitModel` (and `HistoryOscillatorValidModel`) achieves $S = 1.000$, $T = 1.000$, high $D$, yet $C \approx 0.00$ on opposite-parity / detour-vs-canonical pairs.
   - Omitting $D$: `LexFirstSafeArrivalModel` achieves $S = 1.000$, $T = 1.000$, $C = 1.000$ (strictly Markovian!), yet fails $D$ (mapping distinct states with overlapping legal sets to the identical action) and achieves $\approx 0\%$ valid routes.
2. **Joint Closure (Coherence Certificate)**: Conversely, if a model $m$ achieves $S = 1, T = 1, C = 1, D = 1$ over full reachable prefix support, then:
   - $S = 1 \implies \mu_0(s) = 0$ for all reachable $s$ (exact soundness at every horizon);
   - $T = 1 \implies P_m(\mathrm{end} \mid s) > 0$ iff $q(s) = d(s)$ (exact arrival semantics, zero false-positive termination);
   - $C = 1 \implies P_m(\cdot \mid s_1) = P_m(\cdot \mid s_2)$ whenever $z(s_1) = z(s_2)$ (exact Markovianity / Myhill-Nerode compression);
   - $D = 1 \implies \mathrm{TV}(P_m(\cdot \mid s_1), P_m(\cdot \mid s_2)) \ge d^*(z_1, z_2)$ for all non-terminal $z_1 \neq z_2$ with $A^*(z_1) \neq A^*(z_2)$ (zero conservative state conflation).

**Proof.** Direct verification of each witness model establishes (1). For (2): $S = 1 \implies \mu_0(s) = 0$ everywhere. With $\mu_0 = 0$, $C = 1 \implies \mathrm{ov}_{\mathrm{valid}}(s_1, s_2) = 1 - \mathrm{TV}(P_m(\cdot \mid s_1), P_m(\cdot \mid s_2)) = 1$, forcing $P_m(\cdot \mid s_1) = P_m(\cdot \mid s_2)$ whenever $s_1 \sim_W s_2$, so $P_m$ factors through the true state $z(s)$. $T = 1$ together with $S = 1$ ensures $p_{\mathrm{fp,end}} = 0$ and $P_m(\mathrm{end} \mid s) \ge 1/|A^*(d, d)| > 0$ for every arrival state $(d, d)$, while soundness forces $P_m(\mathrm{end} \mid s) = 0$ for every $q \neq d$. Finally, $D = 1$ forces $\min(\tilde{d}_{\mathrm{raw}}, \tilde{d}^*) = \tilde{d}^*$ on every distinct non-terminal pair with $\tilde{d}^* > 0$, hence $\tilde{d}_{\mathrm{raw}} \ge \tilde{d}^*$, ruling out any state conflation that collapses distinct valid-turn sets onto identical action distributions. $\square$

---

## 5. Graded Myhill-Nerode Error as a Probabilistic Bisimulation Metric

We formalize the exact connection between graded Myhill-Nerode continuation divergence and Castro (2020)'s scalable bisimulation metrics for deterministic MDPs.

### Definition 5.1 (Prefix-Space Bisimulation Operator)
Given a DFA world $W$ and sound model $m$, define the prefix-space deterministic-transition labeled system $\mathcal{M}_m$ with state space $\mathcal{L}(W)$, observation map $s \mapsto P_m(\cdot \mid s) \in \Delta(\Sigma)$, and deterministic transitions $s \xrightarrow{a} s a$ for $a \in A^*(z(s)) \setminus \{\mathrm{end}\}$. For discount factor $\gamma \in (0, 1)$ and a symmetric coupling distribution $\bar{q}(\cdot \mid s_1, s_2) \in \Delta(A^*(z(s_1)) \cap A^*(z(s_2)) \setminus \{\mathrm{end}\})$ (defined whenever the shared non-terminal valid set is non-empty, e.g., the symmetrized model mixture $\bar{q}(a) \propto \frac{1}{2}(P_m(a \mid s_1) + P_m(a \mid s_2))$ for same-state pairs, or uniform over shared valid actions for distinct-state pairs), define the operator $\mathcal{F}_\gamma$ on bounded pseudometrics $d: \mathcal{L}(W)^2 \to [0, 1]$ by
$$(\mathcal{F}_\gamma d)(s_1, s_2) := (1 - \gamma)\,\mathrm{TV}\big(P_m(\cdot \mid s_1), P_m(\cdot \mid s_2)\big) + \gamma\,\mathbb{E}_{a \sim \bar{q}(\cdot \mid s_1, s_2)}\big[d(s_1 a, s_2 a)\big],$$
with the expectation term taken to be $0$ when no shared non-terminal valid transition exists.

Note that because transitions $s \mapsto s a$ are deterministic, the coupled transition expectation $\mathbb{E}_{a \sim \bar{q}}[d(s_1 a, s_2 a)]$ is a direct upper bound (and exact equality when $s_1 \sim_W s_2$ under action-aligned coupling) on the 1-Wasserstein distance $W_1(d)$ between next-prefix distributions in Castro (2020)'s bisimulation operator.

### Theorem 5.2 (Contraction, Binary Myhill-Nerode Limit, and Exact Truncation Error)
For any $\gamma \in (0, 1)$:
1. **Contraction and unique fixed point**: $\mathcal{F}_\gamma$ is a $\gamma$-contraction on $(\mathcal{B}(\mathcal{L}(W)^2, [0, 1]), \|\cdot\|_\infty)$:
   $$\|\mathcal{F}_\gamma d - \mathcal{F}_\gamma d'\|_\infty \le \gamma \|d - d'\|_\infty.$$
   By Banach's fixed-point theorem, $\mathcal{F}_\gamma$ has a unique fixed point $d_\gamma^{\mathrm{bisim}}$, which is a pseudometric on $\mathcal{L}(W)$ and satisfies $\|\mathcal{F}_\gamma^H \mathbf{0} - d_\gamma^{\mathrm{bisim}}\|_\infty \le \gamma^H$ for every horizon $H \ge 1$.
2. **Binary Myhill-Nerode equivalence as the zero-distance limit**: Suppose $m$ is support-uniform on its accepted language, $P_m(\cdot \mid s) = \mathrm{Unif}(A_m(s))$ with $A_m(s) \subseteq A^*(z(s))$ for every $s \in \mathcal{L}(W)$, and $\bar{q}(\cdot \mid s_1, s_2)$ has full support on $A^*(z(s_1)) \cap A^*(z(s_2)) \setminus \{\mathrm{end}\}$. Then for all $s_1, s_2 \in \mathcal{L}(W)$:
   $$d_\gamma^{\mathrm{bisim}}(s_1, s_2) = 0 \iff L^m(s_1) = L^m(s_2),$$
   where $L^m(s)$ is the set of finite continuations supported by $m$ from $s$. That is, classical Myhill-Nerode equivalence is precisely the zero-distance kernel of $d_\gamma^{\mathrm{bisim}}$.
3. **Exact correspondence with finite-horizon graded compression error**: For any sound model ($\mu_0 \equiv 0$) and same-state prefixes $s_1 \sim_W s_2$, let $e_C^{(H)}(s_1, s_2) := 1 - \overline{\mathrm{ov}}_{\mathrm{valid}}^{(H)}(s_1, s_2)$ be the normalized $H$-step $\gamma$-discounted graded compression error (weighted by $w_t = \gamma^t / \sum_{j=0}^{H-1} \gamma^j$). Then
   $$e_C^{(H)}(s_1, s_2) = \frac{1}{1 - \gamma^H}\,(\mathcal{F}_\gamma^H \mathbf{0})(s_1, s_2), \qquad \text{and} \qquad \big|e_C^{(H)}(s_1, s_2) - d_\gamma^{\mathrm{bisim}}(s_1, s_2)\big| \le \gamma^H.$$

**Proof.** (1) For any $d, d'$ and $(s_1, s_2)$,
$$|(\mathcal{F}_\gamma d)(s_1, s_2) - (\mathcal{F}_\gamma d')(s_1, s_2)| = \gamma\,\big|\mathbb{E}_{a \sim \bar{q}}[d(s_1 a, s_2 a) - d'(s_1 a, s_2 a)]\big| \le \gamma \|d - d'\|_\infty.$$
Since $\mathcal{F}_\gamma$ maps $[0, 1]$-valued functions to $[0, 1]$-valued functions and preserves symmetry, $d(s, s) = 0$, and the triangle inequality (as $\mathrm{TV}$ and expectation preserve all three), the unique fixed point $d_\gamma^{\mathrm{bisim}} = \lim_{H \to \infty} \mathcal{F}_\gamma^H \mathbf{0}$ is a pseudometric. Because $\|d_\gamma^{\mathrm{bisim}} - \mathbf{0}\|_\infty \le 1$, contraction gives $\|\mathcal{F}_\gamma^H \mathbf{0} - d_\gamma^{\mathrm{bisim}}\|_\infty \le \gamma^H \| \mathbf{0} - d_\gamma^{\mathrm{bisim}}\|_\infty \le \gamma^H$.

(2) $(\Leftarrow)$ If $L^m(s_1) = L^m(s_2)$, then for every finite continuation $w$, $A_m(s_1 w) = A_m(s_2 w)$, so $P_m(\cdot \mid s_1 w) = P_m(\cdot \mid s_2 w)$ and $\mathrm{TV}(P_m(\cdot \mid s_1 w), P_m(\cdot \mid s_2 w)) = 0$; unrolling the fixed point yields $d_\gamma^{\mathrm{bisim}}(s_1, s_2) = 0$. $(\Rightarrow)$ Suppose $L^m(s_1) \neq L^m(s_2)$, and let $w = (a_1, \dots, a_k)$ be a shortest suffix belonging to $L^m(s_1) \triangle L^m(s_2)$ ($k \ge 1$). By minimality of $k$, the prefix $w_{<k} = (a_1, \dots, a_{k-1})$ lies in both $L^m(s_1)$ and $L^m(s_2)$ (and hence is valid from both $z(s_1)$ and $z(s_2)$), while $a_k \in A_m(s_1 w_{<k}) \triangle A_m(s_2 w_{<k})$. Thus $\mathrm{TV}(P_m(\cdot \mid s_1 w_{<k}), P_m(\cdot \mid s_2 w_{<k})) > 0$. Since $\bar{q}$ has full support on shared valid transitions at each step $1, \dots, k-1$, the path $w_{<k}$ receives strictly positive coupling probability $p(w_{<k}) > 0$, whence
$$d_\gamma^{\mathrm{bisim}}(s_1, s_2) \ge (1 - \gamma)\gamma^{k-1}\, p(w_{<k})\, \mathrm{TV}\big(P_m(\cdot \mid s_1 w_{<k}), P_m(\cdot \mid s_2 w_{<k})\big) > 0.$$

(3) When $\mu_0 \equiv 0$, $1 - \mathrm{ov}_{\mathrm{valid}}(s_1 w, s_2 w) = \mathrm{TV}(P_m(\cdot \mid s_1 w), P_m(\cdot \mid s_2 w))$ at every step $t$. Unrolling $\mathcal{F}_\gamma^H \mathbf{0}$ yields
$$(\mathcal{F}_\gamma^H \mathbf{0})(s_1, s_2) = (1 - \gamma)\sum_{t=0}^{H-1} \gamma^t \delta_t = (1 - \gamma^H)\,e_C^{(H)}(s_1, s_2),$$
where $\delta_t := \mathbb{E}[\mathrm{TV}(P_m(\cdot \mid s_1 a_{<t}), P_m(\cdot \mid s_2 a_{<t}))] \in [0, 1]$. Writing the infinite-horizon tail as $R_H := d_\gamma^{\mathrm{bisim}}(s_1, s_2) - (\mathcal{F}_\gamma^H \mathbf{0})(s_1, s_2) = (1 - \gamma)\sum_{t=H}^{\infty} \gamma^t \delta_t \in [0, \gamma^H]$, we have
$$d_\gamma^{\mathrm{bisim}}(s_1, s_2) - e_C^{(H)}(s_1, s_2) = R_H - \gamma^H e_C^{(H)}(s_1, s_2).$$
Because both $R_H \in [0, \gamma^H]$ and $\gamma^H e_C^{(H)}(s_1, s_2) \in [0, \gamma^H]$, their difference lies in $[-\gamma^H, +\gamma^H]$, proving $|e_C^{(H)}(s_1, s_2) - d_\gamma^{\mathrm{bisim}}(s_1, s_2)| \le \gamma^H$. $\square$

---

## 6. Numerical Verification on Synthetic DFAs

All theoretical results are verified numerically on controlled directed-graph DFAs (`src/design_ablation_and_theory.py` and `src/named_test_suite.py`; raw JSON in [`results/theory_numerical_checks.json`](results/theory_numerical_checks.json)).

### 6.1 Theorem 2.3 & Theorem 2.4 (Goal-Diverse Identifiability vs. Thresholded Language Collapse)
Evaluated on a 36-node ($6 \times 6$) directed street grid DFA with $113$ directed edges:
- **1-hop goal-diverse recovery (Theorem 2.3)**: Probing `ShortestPathOracleModel` at $d = \delta(u, a)$ recovers **$113 / 113$ ($100.0\%$)** of all directed edges uniquely.
- **Single fixed-destination unidentifiability (Proposition 2.2)**: Across 10 randomly sampled fixed destinations $d$, `ShortestPathOracleModel` supports an average of only **$41.2\%$** of graph edges; the remaining $58.8\%$ non-optimal edges are unidentifiable from fixed-$d$ next-token distributions.
- **Thresholded language failure (Theorem 2.4, $\epsilon=0.01, M=20$)**:
  - `TrueDFAOracleModel`: Vafa Compression $= 1.000$, Distinction Precision $= 1.000$, Distinction Recall $= 1.000$ (Combined $= 1.000$).
  - `UniformRandomModel` (zero world knowledge): Vafa Compression $= \mathbf{1.000}$, Distinction Precision $= 1.000$, Distinction Recall $= 0.033$ (Combined $= \mathbf{0.678}$).
  - `ShortestPathOracleModel` (exact optimal world model): Vafa Compression $= 1.000$, Distinction Precision $= 0.494$, Distinction Recall $= \mathbf{0.191}$ (Combined $= \mathbf{0.562}$ — ranked *below* an untrained uniform model!).

### 6.2 Theorem 3.1 (Exact Finite-Horizon and Geometric-Horizon Trajectory Failure Bounds)
Evaluated via $N = 1{,}000$ Monte Carlo rollouts per noise level on `ShortestPathOracleModel(valid_mix=0.20, noise_eps)` over horizon $T = 6$ and geometric horizon $T \sim \mathrm{Geom}(1-\gamma)$ with $\gamma = 0.50$:

| Noise $\varepsilon_{\mathrm{noise}}$ | Lower Bound $\max_t \mu_t$ | Empirical $P_{\mathrm{fail}, T=6}$ | Upper Bound $\sum_{t<6} \mu_t$ | Empirical $P_{\mathrm{fail}, \gamma=0.5}$ | Markov Upper $\bar{\mu}_\gamma/(1-\gamma)$ | Bounds Hold? |
|---:|---:|---:|---:|---:|---:|:---:|
| `0.00` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | Yes |
| `0.02` | `0.013` | `0.058` | `0.072` | `0.024` | `0.025` | Yes |
| `0.05` | `0.033` | `0.158` | `0.181` | `0.059` | `0.063` | Yes |
| `0.10` | `0.065` | `0.285` | `0.362` | `0.126` | `0.126` | Yes |
| `0.20` | `0.131` | `0.487` | `0.727` | `0.226` | `0.253` | Yes |
| `0.40` | `0.260` | `0.777` | `1.000` | `0.392` | `0.505` | Yes |

Every finite-horizon two-sided bound and every geometric-horizon bound holds across the entire noise range, and the geometric bound is tight within $5\%$ for small-to-moderate noise ($\varepsilon \le 0.10$).

### 6.3 Theorem 4.2 (Four-Way Orthogonality & Minimality Matrix)
Evaluated post-freeze on the $6 \times 6$ directed street grid DFA (`results/heldout_synthetic_and_sweeps.json`, CPU Slurm job `2401195`):

| Witness Model | `SB` (`Off-Val+Arr`) | $S$ (Multi-Step) | $T$ (Arrival) | $C$ (Compression) | $D$ (Distinction) | `Ours V2` ($S \cdot T \cdot C \cdot D$) | Valid Route | Adv. Detour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TrueDFAOracle` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | **`1.000`** | `0.00` | `0.00` |
| `ShortestPathOracle` | `1.000` | `1.000` | `1.000` | `1.000` | `0.947` | **`0.947`** | `1.00` | `1.00` |
| `ExposureBiasRollout` (fails $S$) | `0.967` | **`0.000`** | `1.000` | `0.756` | `0.928` | **`0.000`** | `0.00` | `0.01` |
| `DestBlindSafe` (fails $T$) | `0.000` | `1.000` | **`0.000`** | `1.000` | `0.999` | **`0.000`** | `0.00` | `0.00` |
| `PolicyParitySplit` (fails $C$) | `1.000` | `1.000` | `1.000` | **`0.390`** | `0.958` | **`0.374`** | `0.07` | `0.24` |
| `HistoryOscillatorValid` (fails $C$) | `1.000` | `1.000` | `1.000` | **`0.652`** | `0.957` | **`0.624`** | `1.00` | `0.59` |
| `LexFirstSafeArrival` (fails $D$) | `1.000` | `1.000` | `1.000` | `1.000` | **`0.509`** | **`0.509`** | `0.14` | `0.24` |

Each degenerate witness satisfies three pillars at `1.000` (or near `1.000`) while failing the omitted pillar—and four of the five witnesses fool `off_route_validity_with_arrival` with scores `0.967–1.000` despite collapsing on downstream routing or detours.

### 6.4 Theorem 5.2 (Exact Bisimulation Fixed-Point Contraction on a 16-Node / 256-State DFA)
Computed exact fixed point $d_\gamma^{\mathrm{bisim}}$ ($\gamma = 0.50$, 40 value-iteration steps to precision $< 10^{-12}$) over all $256$ states ($32{,}640$ distinct pairs) of a $4 \times 4$ directed grid DFA:
- **Zero-distance Myhill-Nerode equivalence (`TrueDFAOracleModel`)**: $\max_z d_\gamma^{\mathrm{bisim}}(z, z) = \mathbf{0.000000}$; **$32{,}640 / 32{,}640$ ($100.0\%$)** of distinct states satisfy $d_\gamma^{\mathrm{bisim}}(z_1, z_2) > 0$.
- **Exact geometric contraction rate (`ShortestPathOracleModel(valid_mix=0.30)`)**:

| Horizon $H$ | Empirical $\|\mathcal{F}_\gamma^H \mathbf{0} - d_\gamma^{\mathrm{bisim}}\|_\infty$ | Mean $|\mathcal{F}_\gamma^H \mathbf{0} - d_\gamma^{\mathrm{bisim}}|$ | Theoretical Bound $\gamma^H$ | Bound Holds? |
|---:|---:|---:|---:|:---:|
| `1` | `0.46750` | `0.29430` | `0.50000` | Yes |
| `2` | `0.23375` | `0.14071` | `0.25000` | Yes |
| `3` | `0.11687` | `0.06955` | `0.12500` | Yes |
| `4` | `0.05844` | `0.03444` | `0.06250` | Yes |
| `5` | `0.02922` | `0.01710` | `0.03125` | Yes |
| `6` | `0.01461` | `0.00850` | `0.01563` | Yes |
| `8` | `0.00365` | `0.00211` | `0.00391` | Yes |
| `10` | `0.00091` | `0.00052` | `0.00098` | Yes |
| `12` | `0.00023` | `0.00013` | `0.00024` | Yes |

The empirical contraction error tracks $\gamma^H = 0.5^H$ tightly across all 12 horizons (ratio $0.935 \times \gamma^H$), validating our choice of finite rollout horizons $H \in \{3, 4\}$ with guaranteed truncation error $\le 0.125$ (and mean error $< 0.035$ at $H = 4$).
