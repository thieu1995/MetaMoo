# Algorithm catalogue

MetaMoo exposes **231 distinct optimizer classes**. Import a class from `metamoo`, set its parameters and call `solve(problem)`. [Choose by problem type](../choosing.md) or look up a name below.

```python
from metamoo import NSGA2, NSGA3, MOEAD, MOPSO

ranking = NSGA2(epoch=100, pop_size=60, seed=42)
directions = NSGA3(epoch=100, pop_size=70, n_divisions=4, seed=42)
decomposition = MOEAD(epoch=100, pop_size=60, n_neighbors=8, seed=42)
swarm = MOPSO(epoch=100, pop_size=60, inertia_weight=0.5, seed=42)
```

## Core solvers and variants

These eleven classes have a separate walkthrough or share a family guide. The [alphabetical list](#alphabetical-list) below covers the other 220 classes and one alias.

| Class | What it does | Usage |
| --- | --- | --- |
| `NSGA1` | Nondominated sorting genetic algorithm with uniform mating | [Editing schedules](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_nsga1.py) |
| `MOPSO` | Multi-objective particle swarm optimization with uniform archive sampling | [Lighting design](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_mopso.py) |
| `MOGWO` | Multi-objective grey wolf optimization with three archived leaders | [Kiosk placement](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_mogwo.py) |
| `IMOPSO` | Select swarm leaders interactively or with a callback | [Training intensity](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_imopso.py) |
| `NSDE` | Differential evolution with rank and crowding | [Differential evolution](../variants.md) |
| `NSDER` | Differential evolution with reference directions | [Reference directions](../variants.md) |
| `SPEA2Plus` | Remove dominated candidates by strength and distance | [Strength selection](../variants.md) |
| `BalancedNSGA2` | Spread tied slots over distinct objective vectors | [Crowding ties](../variants.md) |
| `TruthfulNSGA2` | Use normalized Manhattan distances for crowding | [Distance selection](../variants.md) |
| `CurrentNSGA2` | Refresh crowding after each deletion | [Crowding updates](../variants.md) |
| `DynamicNSGA2` | Grow the population in stages | [Population scheduling](../choosing.md#similar-names-in-the-nsga-ii-family) |

## Alphabetical list

Click a Python class to open a complete example with its constructor, parameter notes, publication and tests. [DP-PPS](dppps.md) is another name for [TriP](trip.md). Both imports refer to the same class.

| Algorithm | Python class | Main mechanism |
|---|---|---|
| A-NSGA-III | [`ANSGA3`](ansga3.md) | Adaptive simplex directions for crowded NSGA-III niches |
| AB-SAEA | [`ABSAEA`](absaea.md) | Switch from angle-only selection to angle-penalized surrogate infill |
| AdaW | [`AdaW`](adaw.md) | Generate weights from archive points in uncovered niches |
| ADSAPSO | [`ADSAPSO`](adsapso.md) | Select informative variables and run a surrogate swarm in the reduced space |
| AGE-II | [`AGEII`](ageii.md) | Minimize the worst additive approximation errors to an epsilon archive |
| AGE-MOEA | [`AGEMOEA`](agemoea.md) | Estimate the front exponent from the point nearest the diagonal |
| AGE-MOEA-II | [`AGEMOEA2`](age2.md) | Estimate curvature by Newton iteration and approximate geodesic distances |
| AR-MOEA | [`ARMOEA`](armoea.md) | Adapt reference rays with an archive and enhanced inverted generational distance |
| BCE-IBEA | [`BCEIBEA`](bce_ibea.md) | Pareto niche exploration coupled to epsilon-IBEA |
| BCE-MOEA/D | [`BCEMOEAD`](bce_moead.md) | Adaptive exploration of sparse Pareto niches alongside decomposition |
| BiCo | [`BiCo`](bico.md) | Approach constraint boundaries from both feasible and infeasible sides |
| BiGE | [`BiGE`](bige.md) | Balance proximity and crowding with a second two-goal Pareto sort |
| BLEAQ-II | [`BLEAQII`](bleaqii.md) | Approximate both the optimal response and the lower optimal value |
| c-DPEA | [`CDPEA`](cdpea.md) | Couple strict and regionally penalized populations for constrained problems |
| C-MOEA/D | [`CMOEAD`](cmoead.md) | Feasibility-first decomposition with PBI for feasible pairs |
| C-TAEA | [`CTAEA`](ctaea.md) | Coordinate convergence and diversity archives for constrained search |
| C-TSEA | [`CTSEA`](ctsea.md) | Two-stage constrained search with adaptive references |
| C3M | [`C3M`](c3m.md) | Process individual constraints in order of difficulty |
| CA-MOEA | [`CAMOEA`](camoea.md) | Fit reference points to irregular fronts with Ward clustering |
| CAEAD | [`CAEAD`](caead.md) | Alternate relaxation and tightening in a constrained helper population |
| CCGDE3 | [`CCGDE3`](ccgde3.md) | Cooperate across two randomly partitioned variable groups using GDE3 |
| CCMO | [`CCMO`](ccmo.md) | Coevolve constrained and unconstrained populations with shared offspring |
| CLIA | [`CLIA`](clia.md) | Cascade clustering with incremental reference learning |
| CMEGL | [`CMEGL`](cmegl.md) | Use a global helper and a variable-size local auxiliary population |
| CMME | [`CMME`](cmme.md) | Combine constraint-aware strength, regional density and theta dominance |
| CMMO | [`CMMO`](cmmo.md) | Share offspring between joint-space and decision-space populations |
| CMOCSO | [`CMOCSO`](cmocso.md) | Share offspring between a constrained competitive swarm and a cooperative genetic population |
| CMOEA-MS | [`CMOEA_MS`](cmoea_ms.md) | Switch between joint density–violation ranking and constraint priority |
| CMOEMT | [`CMOEMT`](cmoemt.md) | Transfer designs between three tasks with different constraint handling |
| CMOPSO | [`CMOPSO`](cmopso.md) | Choose a guide for each particle by angular competition between elites |
| CMOQLMT | [`CMOQLMT`](cmoqlmt.md) | Choose an auxiliary constrained search by Q-learning |
| CMOSMA | [`CMOSMA`](cmosma.md) | Train separate decision maps for constrained and unconstrained populations |
| CNSDE-DVC | [`CNSDEDVC`](cnsdedvc.md) | Classify variables by perturbation sensitivity and alternate two differential searches |
| CoMMEA | [`CoMMEA`](commea.md) | Search for global and local Pareto sets with two cooperating populations |
| CPS-MOEA | [`CPSMOEA`](cpsmoea.md) | Preselect differential trials using nearest-neighbour classification |
| CSEA | [`CSEA`](csea.md) | Classification-assisted selection with radar-grid references |
| DAEA | [`DAEA`](daea.md) | Select binary feature subsets while limiting duplicate objective pairs |
| DCNSGA-III | [`DCNSGA3`](dcnsga3.md) | Tighten a separate dynamic boundary for each constraint |
| DEA-GNG | [`DEAGNG`](deagng.md) | Learn reference directions and local scalarization penalties with growing neural gas |
| DGEA | [`DGEA`](dgea.md) | Generate offspring by adaptive directional sampling |
| DMOEA-eC | [`DMOEAeC`](dmoeaec.md) | Rotate the primary objective and treat the remaining costs as epsilon constraints |
| dMOPSO | [`DMOPSO`](dmopso.md) | Decompose by PBI and restart stagnant particles using Gaussian samples |
| DN-NSGA-II | [`DNNSGA2`](dnnsga2.md) | Compete against nearby decisions and preserve separated designs during survival |
| DNSGA-II | [`DNSGA2`](dnsga2.md) | Detect environmental changes and restart a fraction of NSGA-II |
| DP-PPS | [`DPPPS`](dppps.md) | Compatibility name for TriP |
| DSPCMDE | [`DSPCMDE`](dspcmde.md) | Blend constrained and unconstrained ranks on a cosine schedule |
| DWU | [`DWU`](dwu.md) | Spread solutions in decision space using dominance weights |
| e-MOEA | [`EpsilonMOEA`](epsilonmoea.md) | Evolve a steady-state population alongside an epsilon-box archive |
| EAG-MOEA/D | [`EAGMOEAD`](eag_moead.md) | Credit subproblems whose offspring enter an external population |
| EDN-ARMOEA | [`EDNARMOEA`](ednarmoea.md) | Select expensive evaluations using dropout uncertainty and adaptive reference coverage |
| EFR-RR | [`EFRRR`](efrrr.md) | Restrict ensemble fitness ranking to the closest reference directions |
| EIM-EGO | [`EIMEGO`](eimego.md) | Evaluate the expected improvement matrix against every current Pareto point |
| EMCMO | [`EMCMO`](emcmo.md) | Transfer parents or offspring according to cross-task survival |
| EMMOEA | [`EMMOEA`](emmoea.md) | Select expensive evaluations by expected indicator improvement |
| EMyO-C | [`EMyOC`](emyoc.md) | Cluster normalized objective directions and keep the nearest design to the ideal per cluster |
| ENS-MOEA/D | [`ENSMOEAD`](ens_moead.md) | Learn a distribution over MOEA/D neighborhood sizes |
| ESBCEO | [`ESBCEO`](esbceo.md) | Entropy-guided Bayesian coevolution |
| FDV | [`FDV`](fdv.md) | Refine a fuzzy grid before switching to full precision |
| FLEA | [`FLEA`](flea.md) | Sample large decision spaces along reference directions |
| FRCG-M | [`FRCGM`](frcgm.md) | Run Fletcher–Reeves conjugate gradients on parallel weighted sums |
| g-NSGA-II | [`GNSGA2`](gnsga2.md) | Prioritize solutions Pareto-comparable to an aspiration point |
| GDE3 | [`GDE3`](gde3.md) | Pairwise weak dominance with iterative crowding truncation |
| GFM-MOEA | [`GFMMOEA`](gfmmoea.md) | Guide selection by a fitted power surface |
| GLMO | [`GLMO`](glmo.md) | Grouped and linked polynomial mutation |
| GPSO-M | [`GPSOM`](gpsom.md) | Refine weighted sub-swarm guides with bounded gradient steps |
| GrEA | [`GrEA`](grea.md) | Use grid dominance, neighborhood crowding and cell position for selection |
| HEA | [`HEA`](hea.md) | Hyper-dominance degree with direction coverage |
| HeE-MOEA | [`HeEMOEA`](heemoea.md) | Heterogeneous ensemble lower confidence bounds |
| HHC-MMEA | [`HHCMMEA`](hhcmmea.md) | Hybrid hierarchical clustering for sparse multimodal fronts |
| hpaEA | [`HpaEA`](hpaea.md) | Identify promising points using local hyperplanes |
| HREA | [`HREA`](hrea.md) | Preserve separated local Pareto fronts according to a hierarchy of trade-offs |
| HypE | [`HypE`](hype.md) | Estimate shared hypervolume for mating and iterative front deletion |
| I-DBEA | [`IDBEA`](idbea.md) | Replace one direction at a time using intercepts and adaptive feasibility tolerance |
| I-SIBEA | [`ISIBEA`](isibea.md) | Steer hypervolume selection with accepted and rejected trade-offs |
| I-SMOA | [`ISMOA`](ismoa.md) | Iteratively refine a supervised front one sample at a time |
| IBEA | [`IBEA`](ibea.md) | Adaptive additive-epsilon indicator selection |
| ICMA | [`ICMA`](icma.md) | Use a constraint-aware ratio indicator and a second mating archive |
| IM-MOEA | [`IMMOEA`](immoea.md) | Learn inverse Gaussian processes within angular regions |
| IM-MOEA/D | [`IMMOEAD`](immoead.md) | Route inverse-model trials to their best decomposition neighbourhood |
| IMTCMO | [`IMTCMO`](imtcmo.md) | Mix angular neighbours and elite differential trials in two tasks |
| Izui | [`Izui`](izui.md) | Infer scalarization weights by linear programming and take bounded gradient steps |
| K-RVEA | [`KRVEA`](krvea.md) | Use Kriging uncertainty and reference-vector coverage to select expensive evaluations |
| KnEA | [`KnEA`](knea.md) | Prefer knees of each nondominated front within adaptive neighborhoods |
| KTA2 | [`KTA2`](kta2.md) | Kriging-assisted two-archive search |
| KTS | [`KTS`](kts.md) | Kriging search balancing objective quality and feasibility |
| LCSA | [`LCSA`](lcsa.md) | Alternate decision-space evolution with a search over linear combinations of the population |
| LERD | [`LERD`](lerd.md) | Evolve binary variable partitions as a second optimization problem |
| LMEA | [`LMEA`](lmea.md) | Cluster decision variables by their effect on objective vectors |
| LMOCSO | [`LMOCSO`](lmocso.md) | Accelerate losing particles using the change in velocity |
| LMOEA-DS | [`LMOEADS`](lmoeads.md) | Sample guides from both bounds before two rounds of reproduction |
| LMPFE | [`LMPFE`](lmpfe.md) | Fit separate power surfaces to different parts of the evolving Pareto front |
| LSMOF | [`LSMOF`](lsmof.md) | Optimize distances along paired decision rays using set hypervolume |
| M-PAES | [`MPAES`](mpaes.md) | Combine local Pareto archived evolution strategies with repeated recombination |
| MaOEA-CSS | [`MaOEACSS`](maoeacss.md) | Coordinate angular diversity and scalar convergence in both selection stages |
| MaOEA-DDFC | [`MaOEADDFC`](maoeaddfc.md) | Combine directional diversity with favorable convergence |
| MaOEA-IGD | [`MaOEAIGD`](maoeaigd.md) | Estimate extreme points and assign survivors to an IGD reference plane |
| MaOEA-IT | [`MaOEAIT`](maoeait.md) | Learn a decision subspace before optimizing reference lines independently |
| MaOEA-R&D | [`MaOEARD`](maoeard.md) | Find target points in balanced groups and spread solutions inside their objective bounds |
| MCCMO | [`MCCMO`](mccmo.md) | Merge cooperating constraint populations as their searches stabilize |
| MCEA-D | [`MCEAD`](mcead.md) | Classifier-assisted decomposition with one margin model per direction |
| MGSAEA | [`MGSAEA`](mgsaea.md) | Multigranularity surrogates for expensive constraints |
| MMEA-WI | [`MMEAWI`](mmeawi.md) | Weight the additive epsilon indicator by decision-space proximity |
| MMOPSO | [`MMOPSO`](mmopso.md) | Alternate decomposition guides and random archive guides with genetic search |
| MO-CMA | [`MOCMA`](mocma.md) | Adapt one Gaussian mutation distribution per survivor |
| MO-EGS | [`MOEGS`](moegs.md) | Estimate descent directions from Gaussian probes and adapt the exploration scale |
| MO-L2SMEA | [`MOL2SMEA`](mol2smea.md) | Linear subspace surrogate search with evolving Gaussian directions |
| MO-MFEA | [`MOMFEA`](momfea.md) | Share a normalized decision space across multiple optimization tasks |
| MO-MFEA-II | [`MOMFEAII`](momfeaii.md) | Learn a symmetric matrix of task transfer probabilities |
| MO_Ring_PSO_SCD | [`RingPSOSCD`](ringpsoscd.md) | Maintain personal and ring archives using crowding in two spaces |
| MOCell | [`MOCell`](mocell.md) | Mate inside toroidal neighborhoods and feed archive solutions back to cells |
| MOCGDE | [`MOCGDE`](mocgde.md) | Combine conjugate gradients on aligned variables with differential trials on conflicting ones |
| MOEA/D | [`MOEAD`](moead.md) | Multi-objective evolutionary algorithm based on decomposition with five scalarization choices |
| MOEA/D-AWA | [`MOEADAWA`](moead_awa.md) | Move Chebyshev weights toward sparse parts of the external front |
| MOEA/D-CMA | [`MOEADCMA`](moeadcma.md) | Use covariance adaptation for selected decomposition subproblems |
| MOEA/D-DAE | [`MOEADDAE`](moead_dae.md) | Detect constrained stagnation and temporarily relax penalties |
| MOEA/D-DCWV | [`MOEADDCWV`](moead_dcwv.md) | Control the weight distribution with an intermediate objective value |
| MOEA/D-DE | [`MOEADDE`](moead_de.md) | Differential trials with local or global bounded replacement |
| MOEA/D-DQN | [`MOEADDQN`](moead_dqn.md) | Learn operator values with experience replay and a target network |
| MOEA/D-DRA | [`MOEADDRA`](moead_dra.md) | Dynamic resource allocation by relative scalar improvement |
| MOEA/D-DU | [`MOEADDU`](moead_du.md) | Distance-based replacement of a single neighboring subproblem |
| MOEA/D-DYTS | [`MOEADDYTS`](moead_dyts.md) | Choose reproduction operators with dynamic Thompson sampling |
| MOEA/D-EGO | [`MOEADEGO`](moeadego.md) | Optimize expected improvement for many subproblems with local Gaussian processes |
| MOEA/D-FRRMAB | [`MOEADFRRMAB`](moead_frrmab.md) | Select four differential operators by recent fitness-rate rank |
| MOEA/D-M2M | [`MOEADM2M`](moead_m2m.md) | Solve angular subregions as cooperating multiobjective problems |
| MOEA/D-MRDL | [`MOEADMRDL`](moead_mrdl.md) | Gate neighborhood replacements by maximum relative diversity loss |
| MOEA/D-PaS | [`MOEADPaS`](moead_pas.md) | Choose an Lp scalarization separately for each direction |
| MOEA/D-PFE | [`MOEADPFE`](moead_pfe.md) | Estimate radial front shape and filter directions by an alpha shape |
| MOEA/D-STM | [`MOEADSTM`](moead_stm.md) | Match subproblems and candidate solutions using two preference orders |
| MOEA/D-UR | [`MOEADUR`](moead_ur.md) | Adjust weights when progress stalls and refine clusters of solutions |
| MOEA/D-URAW | [`MOEADURAW`](moead_uraw.md) | Initialize random maximin directions and adapt them by sparsity |
| MOEA/D-VOV | [`MOEADVOV`](moead_vov.md) | Estimate front coverage with projected virtual objective vectors |
| MOEA-DD | [`MOEADD`](moeadd.md) | Balance dominance ranks with decomposition and isolated regions |
| MOEA-DVA | [`MOEADVA`](moeadva.md) | Separate diversity variables from interacting convergence groups |
| MOEA-IGD-NS | [`MOEAIGDNS`](moeaigdns.md) | Truncate the splitting front by enhanced IGD against a diverse archive |
| MOEA-PC | [`MOEAPC`](moeapc.md) | Assign steady-state differential evolution trials to polar grid cells |
| MOEA-PSL | [`MOEAPSL`](moeapsl.md) | Learning sparse Pareto sets in latent spaces |
| MOEA-RE | [`MOEARE`](moeare.md) | Reevaluate perturbed decisions and select robust archive representatives |
| MOMBI-II | [`MOMBI2`](mombi2.md) | Rank by the best R2 scalarization position and adapt normalization from nadir history |
| MOPSO with grid archive | [`GridMOPSO`](gridmopso.md) | Sample swarm leaders by inverse occupancy of repository cells |
| MOPSO-CD | [`MOPSOCD`](mopsocd.md) | Use opposite tails of the crowding distribution for guidance and deletion |
| MOSD | [`MOSD`](mosd.md) | Seek a common descent direction by minimizing the norm of a gradient combination |
| MP-MMEA | [`MPMMEA`](mpmmea.md) | Evolve sparse masks across subpopulations that split and merge |
| MPSO-D | [`MPSOD`](mpsod.md) | Combine swarm and differential moves within decomposed objective regions |
| MSCEA | [`MSCEA`](mscea.md) | Evolve a helper problem with separate constraint boundaries |
| MSCMO | [`MSCMO`](mscmo.md) | Introduce complex constraints according to observed feasibility rates |
| MSEA | [`MSEA`](msea.md) | Switch steady-state selection between convergence, spacing and joint improvement |
| MSKEA | [`MSKEA`](mskea.md) | Combine single-coordinate probes, front variation and elite mask votes in stages |
| MSOPS-II | [`MSOPS2`](msops2.md) | Generate target directions and compare solutions with their best valid competitors |
| MTCMO | [`MTCMO`](mtcmo.md) | Tighten an auxiliary violation limit while solving the main task |
| MTS | [`MTS`](mts.md) | Grade three local searches along competing trajectories |
| MultiObjectiveEGO | [`MultiObjectiveEGO`](multiobjectiveego.md) | Fit a local achievement scalarization surrogate along successive reference rays |
| MyO-DEMR | [`MyODEMR`](myodemr.md) | Restrict differential mutation per coordinate and fill a front from shifted simplex targets |
| NBLEA | [`NBLEA`](nblea.md) | Nest a follower search inside a leader search |
| NMPSO | [`NMPSO`](nmpso.md) | Balance convergence and shifted density in a hybrid particle and genetic search |
| NNIA | [`NNIA`](nnia.md) | Clone sparsely surrounded nondominated solutions in proportion to crowding |
| NSGA-II | [`NSGA2`](nsga2.md) | Nondominated sorting genetic algorithm with elitism, feasibility and crowding |
| NSGA-II+ARSBX | [`NSGA2ARSBX`](nsga2arsbx.md) | Adapt the share of simulated binary crossovers performed in principal coordinates |
| NSGA-II-conflict | [`ConflictNSGA2`](conflictnsga2.md) | Cycle between global selection and objective subspaces formed by correlation conflict |
| NSGA-II-DTI | [`NSGA2DTI`](nsga2dti.md) | Optimize mean effective objectives over perturbations of each design |
| NSGA-II-SDR | [`NSGA2SDR`](nsga2sdr.md) | Strengthen dominance by comparing convergence within adaptive angular niches |
| NSGA-III | [`NSGA3`](nsga3.md) | Nondominated sorting genetic algorithm with reference-direction niching |
| NSLS | [`NSLS`](nsls.md) | Search in opposite coordinate directions and keep distant trade-offs |
| one-by-one EA | [`OneByOneEA`](onebyoneea.md) | Select one point at a time and defer neighbors and dominated points |
| OSP-NSDE | [`OSPNSDE`](ospnsde.md) | Objective-space prediction for nondominated differential evolution |
| ParEGO | [`ParEGO`](parego.md) | Search for expected improvement under random augmented Chebyshev weights |
| PB-NSGA-III | [`PBNSGA3`](pbnsga3.md) | Use a Pareto front of convergence and novelty to select expensive evaluations |
| PB-RVEA | [`PBRVEA`](pbrvea.md) | Pareto-rank trial points by predicted convergence and novelty |
| PC-SAEA | [`PCSAEA`](pcsaea.md) | Pairwise comparison surrogates for expensive optimization |
| PeEA | [`PeEA`](peea.md) | Estimate front curvature and reward solutions separated by dimensional margin |
| PESA-II | [`PESA2`](pesa2.md) | Choose occupied objective cells before choosing parents |
| PICEA-g | [`PICEAg`](piceag.md) | Coevolve candidate solutions and aspirational objective vectors |
| PM-MOEA | [`PMMOEA`](pmmoea.md) | Mine upper and lower activity patterns to guide sparse offspring |
| POCEA | [`POCEA`](pocea.md) | Generate paired offspring from reference-vector neighborhoods |
| PPS | [`PPS`](pps.md) | Push without constraints, then pull toward feasibility |
| PREA | [`PREA`](prea.md) | Estimate a promising region using directed relative improvements |
| r-NSGA-II | [`RNSGA2`](rnsga2.md) | Refine Pareto ties by weighted distance to aspiration points |
| REMO | [`REMO`](remo.md) | Expensive optimization by relation learning and prediction |
| RGA-M1-2 | [`RGAM12`](rgam12.md) | Model objectives and individual constraint violations with Kriging |
| RGA-M2-2 | [`RGAM22`](rgam22.md) | Combine normalized violations into one Kriging response |
| RM-MEDA | [`RMMEDA`](rmmeda.md) | Sample locally linear models of the Pareto set |
| RMOEA-DVA | [`RMOEADVA`](rmoeadva.md) | Separate coordinates by sensitivity to perturbation ranks |
| RPD-NSGA-II | [`RPDNSGA2`](rpdnsga2.md) | Refine nondominated layers by PBI competition within reference directions |
| RPEA | [`RPEA`](rpea.md) | Shift sparsely populated front points and match survivors to the resulting targets |
| RSEA | [`RSEA`](rsea.md) | Balance convergence and diversity on a two-dimensional radial grid |
| RVEA | [`RVEA`](rvea.md) | Select one representative per occupied reference vector by angle-penalized distance |
| RVEA-iGNG | [`RVEAiGNG`](rveaigng.md) | Adapt reference vectors by learning the occupied front geometry |
| RVEAa | [`RVEAa`](rveaa.md) | Regenerate empty reference directions to explore irregular fronts |
| S-CDAS | [`SCDAS`](scdas.md) | Refine each Pareto layer using self-controlled dominance areas |
| S-ECSO | [`SECSO`](secso.md) | Promote sparse decisions before competitions among three sub-swarms |
| S-NSGA-II | [`SNSGA2`](snsga2.md) | Sample sparse stripes and vary values separately from zero patterns |
| S3-CMA-ES | [`S3CMAES`](s3cmaes.md) | Optimize interaction groups with small covariance-adapting subpopulations |
| SGEA | [`SGEA`](sgea.md) | Combine steady-state updates and generational elitism in changing environments |
| SGECF | [`SGECF`](sgecf.md) | Sparsity-guided elitist coevolution |
| SIBEA | [`SIBEA`](sibea.md) | Iteratively remove the least valuable indicator contributor at the worst dominance rank |
| SIBEA-kEMOSS | [`SIBEAkEMOSS`](sibea_kemoss.md) | Periodically select a small objective subset for SIBEA |
| SLMEA | [`SLMEA`](slmea.md) | Cluster sparse decision masks by activation patterns |
| SMEA | [`SMEA`](smea.md) | Learn neighbourhoods in decision space with a self-organizing map |
| SMOA | [`SMOA`](smoa.md) | Infer missing designs from a sampled front |
| SMPSO | [`SMPSO`](smpso.md) | Constrict particle speeds and limit each component to half its search range |
| SMS-EGO | [`SMSEGO`](smsego.md) | Use optimistic Kriging predictions to maximize S-metric improvement |
| SMS-EMOA | [`SMSEMOA`](smsemoa.md) | Delete the smallest exclusive hypervolume contributor on the worst front |
| SparseEA | [`SparseEA`](sparseea.md) | Learn which variables to activate using one-coordinate probes |
| SparseEA2 | [`SparseEA2`](sparseea2.md) | Link ordered group mutation to sparse mask updates |
| SPEA-R | [`SPEAR`](spear.md) | Local and global strength in angular subregions |
| SPEA2 | [`SPEA2`](spea2.md) | Strength Pareto evolutionary algorithm with lexicographic archive truncation |
| SPEA2+SDE | [`SPEA2SDE`](spea2_sde.md) | Shifted neighborhood density for many-objective SPEA2 |
| SRA | [`SRA`](sra.md) | Stochastically rank solutions by additive epsilon and shift-based density |
| SSCEA | [`SSCEA`](sscea.md) | Vary convergence and diversity subspaces using two archives |
| t-DEA | [`ThetaDEA`](theta_dea.md) | Rank candidates within reference clusters using theta dominance |
| TiGE-2 | [`TiGE2`](tige2.md) | Rank proximity and crowding before trading their joint rank against constraint violation |
| ToP | [`ToP`](top.md) | Start from a constrained scalar search and then diversify by Pareto rank |
| TPCMaO | [`TPCMaO`](tpcmao.md) | Transfer feasible solutions between populations and relax a third search |
| TriMOEA-TA&R | [`TriMOEATAR`](trimoeatar.md) | Recombine locally converged decisions with a diverse trade-off archive |
| TriP | [`TriP`](trip.md) | Combine push–pull decomposition with two cooperating genetic populations |
| TS-NSGA-II | [`TSNSGA2`](tsnsga2.md) | Switch from subregion competition to level-based directional sampling |
| TSTI | [`TSTI`](tsti.md) | Rank proximity, crowding and violation before constrained strength selection |
| Two_Arch2 | [`TwoArch2`](twoarch2.md) | Couple an indicator archive with a Pareto archive spread by fractional distances |
| URCMO | [`URCMO`](urcmo.md) | Constrained coevolution guided by front relationships |
| VaEA | [`VaEA`](vaea.md) | Fill angular gaps and replace near-collinear points by better converged neighbors |
| WOF | [`WOF`](wof.md) | Optimize shared weights for groups of decision variables |
| WV-MOEA-P | [`WVMOEAP`](wvmoeap.md) | Search several preferred directions with stable matching |

## Implementation notes

The reference for the MATLAB review is the 2023 PlatEMO snapshot. We read the algorithms and their helpers, and implement their mathematical mechanisms in MetaMoo's Python API. The examples and tests run without MATLAB or access to the snapshot. A comparison of source and equations does not imply identical stochastic trajectories or a reproduction of a paper's experiments. Where only part of a paper is accessible, the method page describes the scope of the check.

Platform reference — Y. Tian, R. Cheng, X. Zhang and Y. Jin, [PlatEMO, a MATLAB platform for evolutionary multi-objective optimization](https://doi.org/10.1109/MCI.2017.2742868), IEEE Computational Intelligence Magazine 12(4), 2017, pp. 73–87.
