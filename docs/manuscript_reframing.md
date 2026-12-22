# Manuscript reframing: unequal opportunities to verify

This is a paper-development note for the computational/theoretical version of
the manuscript. It is not a claim that the new simulations have already been
run on every empirical network.

## Working title

**Unequal opportunities to verify generate persistent divides in trust**

Alternative, closer to the current title: **Costly verification creates
persistent divides in trust without partisan preferences**.

## Central contribution

The paper's broad contribution should be about the distribution of
opportunities to learn whether a verification tool is reliable. A checker can
be equally available in a formal sense and still be practically inaccessible
to agents for whom verification costs more than its expected benefit. Even
among those for whom checking could pay, low initial trust can prevent the
first use. Among those who do try, adverse early outcomes can push estimated
quality below the checking threshold; a myopic stopping rule then removes
the observations that could correct the estimate.

The result is persistent inequality in *experiential access to verifier
reliability*. Differences in trust need not begin with different identities,
partisan commitments, or different objective checker quality.

This wording is intentionally narrower than a claim that non-checkers are
generally less knowledgeable. In the baseline engine, every agent reached by
an item receives its ground truth; only agents who check update beliefs about
the checker's TPR and FPR. A broader claim about unequal access to factual
knowledge would require an explicit information-access or feedback mechanism.

## Claims and what supports them

| Claim | Current support | Appropriate status |
|---|---|---|
| A costly verifier creates a stake-dependent threshold for profitable checking. | Exact payoff comparison and the threshold proposition in model/epistemic_inequality.md. | Analytical result under stated assumptions. |
| The threshold creates three ex-ante groups: priced out, viable but initially inactive, and initially eligible. | Agent-level threshold classification and population-share functions. | Analytical classification; the population shares depend on the degree distribution and parameter values. |
| A good checker can be abandoned after an unlucky early sequence. | First-passage proposition and a test against model/trapmodel.py. | Positive-probability result for the specified i.i.d., full-feedback one-agent process; not a claim about the magnitude of the effect in people. |
| Two objectively identical checkers can acquire distinct user followings. | Existing two-checker network experiments. | Computational result under the model's learning and stopping rules. |
| Audience incentives shape who checks and the resulting trust distribution. | Existing separate-stake experiments and the new joint gain/loss exponent design. | Computational comparative statics; the new design still needs its substantive run and analysis on the paper's target network. |
| Similar patterns explain real-world institutional distrust. | Existing survey/contextual material is not a direct test of the mechanism. | Motivation or observational context only; not causal validation. |

Keep these evidentiary labels visible in the abstract, results, and discussion.
In particular, do not describe the agent-based model as an empirical
validation of a psychological mechanism.

## Results sequence for the paper

1. **The economics of attempting to verify.** Start with the payoff
   comparison and the threshold. Show how the audience changes the threshold,
   then distinguish the ex-ante priced-out and viable-but-inactive groups
   from the agents who initially have an incentive to check.

2. **The dynamics of learning and stopping.** Show example trajectories and
   the first-passage barrier. Separate agents who never check from agents who
   check and later stop. Report the first-check outcome gradient, but do not
   equate a bad first check with the entire explanation: most inactive users
   in the baseline never try.

3. **Trust divergence between identical checkers.** Retain the two-checker
   result as a distinct implication: identical quality does not guarantee
   identical user followings when experience is private and trying a checker
   is costly. State exactly which users are included in each trust-distribution
   measure.

4. **Consequences and boundary conditions.** Present reach and welfare as
   consequences within the model, not as direct societal estimates. Show
   where the mechanism survives changes in audience incentives, feedback,
   networks, starting beliefs, and checker quality. Report trust dispersion
   and calibration alongside the dip statistic, because a larger dip is not
   interchangeable with greater epistemic inequality.

5. **Interventions.** Distinguish the group each intervention can reach:
   a cost reduction can reach economically excluded agents, while random
   re-engagement can reach agents who stopped despite the checker being
   worthwhile. Public information about checker quality would address the
   private-learning barrier more directly, but it is a separate mechanism
   unless implemented and tested.

## Outcomes to prioritize

For every focal parameter comparison, report:
- economically priced-out share;
- viable-but-inactive share at the start;
- initially eligible share;
- ever-checked share and checked-then-stopped share;
- final share below the agent's checking threshold;
- checking rate by degree or audience quantile;
- trust standard deviation and variance;
- trust bias, MAE and MSE relative to true checker informativeness;
- the existing dip statistic as a measure of distributional shape;
- true-item and fake-item reach, and welfare where relevant.

These measures answer different questions. The dip statistic describes
multimodality; variance describes dispersion; MSE describes calibration.
None should be used as a substitute for the others.

## Computation needed before making the broader claim

The existing one-dimensional stakes comparison identifies an important
specification tension that the joint sweep should address. In the baseline
(both stakes proportional to audience), the model's Spearman correlation
between audience size and fake share is -0.65, while the corresponding data
benchmark is +0.36. Making the penalty for a fake constant while retaining an
audience-proportional gain moves the model correlation to +0.40, but the
one-checker trust dip falls from 0.188 to 0.149. The two-checker split remains
(the clear-favourite share is 0.70 under a constant penalty). Making both
stakes constant nearly removes the one-checker split (dip 0.008), even though
the two-checker result remains. These are existing computational results,
not empirical validation. They motivate varying gain and loss exponents
jointly: the key question is whether more realistic degree–fake-sharing
association can coexist with persistent one-checker trust inequality.

The new joint exponent experiment should first be run on the Twitter network
with the repository's original settings and a sufficiently replicated design.
The main comparison is not just whether the dip remains positive: it is
whether the composition of the three ex-ante groups, the checked-then-stopped
share, and trust calibration change when the gain and loss stakes scale
differently with audience size.

Use the same seeds across exponent pairs to share initial graph and prior
draws, but describe this as common initial conditions rather than perfectly
paired trajectories: agent decisions can cause the random streams to diverge.
Report replicate-level results and uncertainty intervals. Then compare a
small, preselected set of contrasting exponent combinations across the
available alternative networks, rather than launching another enormous
unfocused parameter sweep.

The smoke experiment in GitHub Actions is a software integration check on a
small generated network. It is not a paper result and should not be cited as
evidence for the substantive claims.

## Positioning empirical material

Use existing survey series, public platform data, or observational network
patterns to establish that confidence in information institutions and
unequal participation in verification are consequential phenomena. Do not
present broad trends in press confidence as a test of the model's mechanism:
they do not observe individual verification costs, checker exposure, early
checker outcomes, or the counterfactual trust updates required by the theory.

A focused human experiment remains a valuable next project, but the
computational paper should stand on its analytical propositions,
transparent simulations, and carefully delimited observational context.

## Main limitation to state plainly

The mechanism depends on myopic decisions and on a lack of social pooling of
checker-quality information. People do not learn the checker's reliability
from peers in the baseline; they learn it from their own checked outcomes.
This is a substantive assumption, not a harmless implementation detail.
Social learning, forward-looking exploration, and richer forms of public
auditing are important extensions, but adding them together now would obscure
which mechanism produces the result. Treat them as separate extensions and
show how each changes the first-passage barrier and the distribution of
verification opportunities.
