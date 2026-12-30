#!/usr/bin/env python
# Created by "Thieu" at 10:23 AM, 10/10/2024 -------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

__version__ = "0.3.0.dev0"

from metamoo.algorithms.absaea import ABSAEA
from metamoo.algorithms.adaw import AdaW
from metamoo.algorithms.adsapso import ADSAPSO
from metamoo.algorithms.age2 import AGEMOEA2
from metamoo.algorithms.ageii import AGEII
from metamoo.algorithms.agemoea import AGEMOEA
from metamoo.algorithms.ansga3 import ANSGA3
from metamoo.algorithms.armoea import ARMOEA
from metamoo.algorithms.balanced_nsga2 import BalancedNSGA2
from metamoo.algorithms.bce_ibea import BCEIBEA
from metamoo.algorithms.bce_moead import BCEMOEAD
from metamoo.algorithms.bico import BiCo
from metamoo.algorithms.bige import BiGE
from metamoo.algorithms.bleaqii import BLEAQII
from metamoo.algorithms.c3m import C3M
from metamoo.algorithms.caead import CAEAD
from metamoo.algorithms.camoea import CAMOEA
from metamoo.algorithms.ccgde3 import CCGDE3
from metamoo.algorithms.ccmo import CCMO
from metamoo.algorithms.cdpea import CDPEA
from metamoo.algorithms.clia import CLIA
from metamoo.algorithms.cmegl import CMEGL
from metamoo.algorithms.cmme import CMME
from metamoo.algorithms.cmmo import CMMO
from metamoo.algorithms.cmocso import CMOCSO
from metamoo.algorithms.cmoea_ms import CMOEA_MS
from metamoo.algorithms.cmoead import CMOEAD
from metamoo.algorithms.cmoemt import CMOEMT
from metamoo.algorithms.cmopso import CMOPSO
from metamoo.algorithms.cmoqlmt import CMOQLMT
from metamoo.algorithms.cmosma import CMOSMA
from metamoo.algorithms.cnsdedvc import CNSDEDVC
from metamoo.algorithms.commea import CoMMEA
from metamoo.algorithms.conflictnsga2 import ConflictNSGA2
from metamoo.algorithms.cpsmoea import CPSMOEA
from metamoo.algorithms.csea import CSEA
from metamoo.algorithms.ctaea import CTAEA
from metamoo.algorithms.ctsea import CTSEA
from metamoo.algorithms.current_nsga2 import CurrentNSGA2
from metamoo.algorithms.daea import DAEA
from metamoo.algorithms.dcnsga3 import DCNSGA3
from metamoo.algorithms.deagng import DEAGNG
from metamoo.algorithms.dgea import DGEA
from metamoo.algorithms.dmoeaec import DMOEAeC
from metamoo.algorithms.dmopso import DMOPSO
from metamoo.algorithms.dnnsga2 import DNNSGA2
from metamoo.algorithms.dnsga2 import DNSGA2
from metamoo.algorithms.dppps import DPPPS
from metamoo.algorithms.dspcmde import DSPCMDE
from metamoo.algorithms.dwu import DWU
from metamoo.algorithms.dynamic_nsga2 import DynamicNSGA2
from metamoo.algorithms.eag_moead import EAGMOEAD
from metamoo.algorithms.ednarmoea import EDNARMOEA
from metamoo.algorithms.efrrr import EFRRR
from metamoo.algorithms.eimego import EIMEGO
from metamoo.algorithms.emcmo import EMCMO
from metamoo.algorithms.emmoea import EMMOEA
from metamoo.algorithms.emyoc import EMyOC
from metamoo.algorithms.ens_moead import ENSMOEAD
from metamoo.algorithms.epsilonmoea import EpsilonMOEA
from metamoo.algorithms.esbceo import ESBCEO
from metamoo.algorithms.fdv import FDV
from metamoo.algorithms.flea import FLEA
from metamoo.algorithms.frcgm import FRCGM
from metamoo.algorithms.gde3 import GDE3
from metamoo.algorithms.gfmmoea import GFMMOEA
from metamoo.algorithms.glmo import GLMO
from metamoo.algorithms.gnsga2 import GNSGA2
from metamoo.algorithms.gpsom import GPSOM
from metamoo.algorithms.grea import GrEA
from metamoo.algorithms.gridmopso import GridMOPSO
from metamoo.algorithms.hea import HEA
from metamoo.algorithms.heemoea import HeEMOEA
from metamoo.algorithms.hhcmmea import HHCMMEA
from metamoo.algorithms.hpaea import HpaEA
from metamoo.algorithms.hrea import HREA
from metamoo.algorithms.hype import HypE
from metamoo.algorithms.ibea import IBEA
from metamoo.algorithms.icma import ICMA
from metamoo.algorithms.idbea import IDBEA
from metamoo.algorithms.immoea import IMMOEA
from metamoo.algorithms.immoead import IMMOEAD
from metamoo.algorithms.imopso import IMOPSO
from metamoo.algorithms.imtcmo import IMTCMO
from metamoo.algorithms.isibea import ISIBEA
from metamoo.algorithms.ismoa import ISMOA
from metamoo.algorithms.izui import Izui
from metamoo.algorithms.knea import KnEA
from metamoo.algorithms.krvea import KRVEA
from metamoo.algorithms.kta2 import KTA2
from metamoo.algorithms.kts import KTS
from metamoo.algorithms.lcsa import LCSA
from metamoo.algorithms.lerd import LERD
from metamoo.algorithms.lmea import LMEA
from metamoo.algorithms.lmocso import LMOCSO
from metamoo.algorithms.lmoeads import LMOEADS
from metamoo.algorithms.lmpfe import LMPFE
from metamoo.algorithms.lsmof import LSMOF
from metamoo.algorithms.maoeacss import MaOEACSS
from metamoo.algorithms.maoeaddfc import MaOEADDFC
from metamoo.algorithms.maoeaigd import MaOEAIGD
from metamoo.algorithms.maoeait import MaOEAIT
from metamoo.algorithms.maoeard import MaOEARD
from metamoo.algorithms.mccmo import MCCMO
from metamoo.algorithms.mcead import MCEAD
from metamoo.algorithms.mgsaea import MGSAEA
from metamoo.algorithms.mmeawi import MMEAWI
from metamoo.algorithms.mmopso import MMOPSO
from metamoo.algorithms.mocell import MOCell
from metamoo.algorithms.mocgde import MOCGDE
from metamoo.algorithms.mocma import MOCMA
from metamoo.algorithms.moead import MOEAD
from metamoo.algorithms.moead_awa import MOEADAWA
from metamoo.algorithms.moead_dae import MOEADDAE
from metamoo.algorithms.moead_dcwv import MOEADDCWV
from metamoo.algorithms.moead_de import MOEADDE
from metamoo.algorithms.moead_dqn import MOEADDQN
from metamoo.algorithms.moead_dra import MOEADDRA
from metamoo.algorithms.moead_du import MOEADDU
from metamoo.algorithms.moead_dyts import MOEADDYTS
from metamoo.algorithms.moead_frrmab import MOEADFRRMAB
from metamoo.algorithms.moead_m2m import MOEADM2M
from metamoo.algorithms.moead_mrdl import MOEADMRDL
from metamoo.algorithms.moead_pas import MOEADPaS
from metamoo.algorithms.moead_pfe import MOEADPFE
from metamoo.algorithms.moead_stm import MOEADSTM
from metamoo.algorithms.moead_ur import MOEADUR
from metamoo.algorithms.moead_uraw import MOEADURAW
from metamoo.algorithms.moead_vov import MOEADVOV
from metamoo.algorithms.moeadcma import MOEADCMA
from metamoo.algorithms.moeadd import MOEADD
from metamoo.algorithms.moeadego import MOEADEGO
from metamoo.algorithms.moeadva import MOEADVA
from metamoo.algorithms.moeaigdns import MOEAIGDNS
from metamoo.algorithms.moeapc import MOEAPC
from metamoo.algorithms.moeapsl import MOEAPSL
from metamoo.algorithms.moeare import MOEARE
from metamoo.algorithms.moegs import MOEGS
from metamoo.algorithms.mogwo import MOGWO
from metamoo.algorithms.mol2smea import MOL2SMEA
from metamoo.algorithms.mombi2 import MOMBI2
from metamoo.algorithms.momfea import MOMFEA
from metamoo.algorithms.momfeaii import MOMFEAII
from metamoo.algorithms.mopso import MOPSO
from metamoo.algorithms.mopsocd import MOPSOCD
from metamoo.algorithms.mosd import MOSD
from metamoo.algorithms.mpaes import MPAES
from metamoo.algorithms.mpmmea import MPMMEA
from metamoo.algorithms.mpsod import MPSOD
from metamoo.algorithms.mscea import MSCEA
from metamoo.algorithms.mscmo import MSCMO
from metamoo.algorithms.msea import MSEA
from metamoo.algorithms.mskea import MSKEA
from metamoo.algorithms.msops2 import MSOPS2
from metamoo.algorithms.mtcmo import MTCMO
from metamoo.algorithms.mts import MTS
from metamoo.algorithms.multiobjectiveego import MultiObjectiveEGO
from metamoo.algorithms.myodemr import MyODEMR
from metamoo.algorithms.nblea import NBLEA
from metamoo.algorithms.nmpso import NMPSO
from metamoo.algorithms.nnia import NNIA
from metamoo.algorithms.nsde import NSDE
from metamoo.algorithms.nsder import NSDER
from metamoo.algorithms.nsga1 import NSGA1
from metamoo.algorithms.nsga2 import NSGA2
from metamoo.algorithms.nsga2arsbx import NSGA2ARSBX
from metamoo.algorithms.nsga2dti import NSGA2DTI
from metamoo.algorithms.nsga2sdr import NSGA2SDR
from metamoo.algorithms.nsga3 import NSGA3
from metamoo.algorithms.nsls import NSLS
from metamoo.algorithms.onebyoneea import OneByOneEA
from metamoo.algorithms.ospnsde import OSPNSDE
from metamoo.algorithms.parego import ParEGO
from metamoo.algorithms.pbnsga3 import PBNSGA3
from metamoo.algorithms.pbrvea import PBRVEA
from metamoo.algorithms.pcsaea import PCSAEA
from metamoo.algorithms.peea import PeEA
from metamoo.algorithms.pesa2 import PESA2
from metamoo.algorithms.piceag import PICEAg
from metamoo.algorithms.pmmoea import PMMOEA
from metamoo.algorithms.pocea import POCEA
from metamoo.algorithms.pps import PPS
from metamoo.algorithms.prea import PREA
from metamoo.algorithms.remo import REMO
from metamoo.algorithms.rgam12 import RGAM12
from metamoo.algorithms.rgam22 import RGAM22
from metamoo.algorithms.ringpsoscd import RingPSOSCD
from metamoo.algorithms.rmmeda import RMMEDA
from metamoo.algorithms.rmoeadva import RMOEADVA
from metamoo.algorithms.rnsga2 import RNSGA2
from metamoo.algorithms.rpdnsga2 import RPDNSGA2
from metamoo.algorithms.rpea import RPEA
from metamoo.algorithms.rsea import RSEA
from metamoo.algorithms.rvea import RVEA
from metamoo.algorithms.rveaa import RVEAa
from metamoo.algorithms.rveaigng import RVEAiGNG
from metamoo.algorithms.s3cmaes import S3CMAES
from metamoo.algorithms.scdas import SCDAS
from metamoo.algorithms.secso import SECSO
from metamoo.algorithms.sgea import SGEA
from metamoo.algorithms.sgecf import SGECF
from metamoo.algorithms.sibea import SIBEA
from metamoo.algorithms.sibea_kemoss import SIBEAkEMOSS
from metamoo.algorithms.slmea import SLMEA
from metamoo.algorithms.smea import SMEA
from metamoo.algorithms.smoa import SMOA
from metamoo.algorithms.smpso import SMPSO
from metamoo.algorithms.smsego import SMSEGO
from metamoo.algorithms.smsemoa import SMSEMOA
from metamoo.algorithms.snsga2 import SNSGA2
from metamoo.algorithms.sparseea import SparseEA
from metamoo.algorithms.sparseea2 import SparseEA2
from metamoo.algorithms.spea2 import SPEA2
from metamoo.algorithms.spea2_plus import SPEA2Plus
from metamoo.algorithms.spea2_sde import SPEA2SDE
from metamoo.algorithms.spear import SPEAR
from metamoo.algorithms.sra import SRA
from metamoo.algorithms.sscea import SSCEA
from metamoo.algorithms.theta_dea import ThetaDEA
from metamoo.algorithms.tige2 import TiGE2
from metamoo.algorithms.top import ToP
from metamoo.algorithms.tpcmao import TPCMaO
from metamoo.algorithms.trimoeatar import TriMOEATAR
from metamoo.algorithms.trip import TriP
from metamoo.algorithms.truthful_nsga2 import TruthfulNSGA2
from metamoo.algorithms.tsnsga2 import TSNSGA2
from metamoo.algorithms.tsti import TSTI
from metamoo.algorithms.twoarch2 import TwoArch2
from metamoo.algorithms.urcmo import URCMO
from metamoo.algorithms.vaea import VaEA
from metamoo.algorithms.wof import WOF
from metamoo.algorithms.wvmoeap import WVMOEAP
from metamoo.core.crossover import (
    ArithmeticCrossover,
    Crossover,
    MultiPointsCrossover,
    OnePointCrossover,
    SBXCrossover,
    UniformCrossover,
)
from metamoo.core.mutator import (
    GaussianFlipMutator,
    InversionMutator,
    Mutator,
    PolynomialMutator,
    ScrambleMutator,
    SwapMutator,
    UniformFlipMutator,
)
from metamoo.core.optimizer import Optimizer
from metamoo.core.problem import Problem
from metamoo.core.prototype import Agent, Population
from metamoo.core.repairer import (
    BoundRepair,
    CircularRepair,
    GaussianRandomRepair,
    Repairer,
    UniformRandomRepair,
)
from metamoo.core.selector import (
    BinarySelector,
    Nsga2Selector,
    Nsga3Selector,
    NsgaSelector,
    Selector,
    TournamentSelector,
)
from metamoo.core.space import (
    BaseVar,
    BinaryVar,
    BoolVar,
    FloatVar,
    IntegerVar,
    LabelEncoder,
    MixedSetVar,
    PermutationVar,
    StringVar,
    TransferBinaryVar,
    TransferBoolVar,
)
from metamoo.visualizer.coordinate import ParallelCoordinatePlot
from metamoo.visualizer.heatmap import HeatmapPlot
from metamoo.visualizer.histogram import HistogramPlot
from metamoo.visualizer.progress import ConvergencePlot, FrontEvolutionPlot, ParetoFrontPlot
from metamoo.visualizer.radar import RadarPlot
from metamoo.visualizer.scatter import ScatterPlot
from metamoo.visualizer.surface import SurfacePlot
from metamoo.visualizer.tradeoff import TradeOffPlot
