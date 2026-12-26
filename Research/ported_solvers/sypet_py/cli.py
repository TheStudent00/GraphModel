"""1-to-1 Python translation of `edu/utexas/sypet/Cli.java` (commit 82cbf47)."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence


class Cli:
    """Exact port of `edu.utexas.sypet.Cli` using Python `argparse`."""

    def __init__(self, args: Sequence[str]) -> None:
        self._args = list(args)
        self.filename: Optional[str] = None
        self.verbose: bool = False
        self.timeout: int = 600000
        self.roundRobinIterationsLimit: int = 100
        self.roundRobinRange: int = 2
        self.roundRobinFlag: bool = True
        self.solverLimit: int = 5

    def getSolverLimit(self) -> int:
        return self.solverLimit

    def getFilename(self) -> Optional[str]:
        return self.filename

    def getVerbose(self) -> bool:
        return self.verbose

    def getTimeout(self) -> int:
        return self.timeout

    def getRobinLimit(self) -> int:
        return self.roundRobinIterationsLimit

    def getRobinRange(self) -> int:
        return self.roundRobinRange

    def getRoundRobin(self) -> bool:
        return self.roundRobinFlag

    def printOptions(self) -> None:
        print("----------Options")
        print("Verbose:", self.verbose)
        print("Timeout:", self.timeout)
        print("Round Robin:", self.roundRobinFlag)
        print("Round Robin Iterations:", self.roundRobinIterationsLimit)
        print("Round Robin Range:", self.roundRobinRange)
        print("Solver limit:", self.solverLimit)

    def parse(self) -> None:
        parser = argparse.ArgumentParser(prog="Main", description="SyPet Python Port CLI")
        parser.add_argument("-f", "--file", dest="file", required=True, help="Json filename.")
        parser.add_argument("-v", "--verb", dest="verb", action="store_true", help="Verbose.")
        parser.add_argument("-t", "--time", dest="time", type=int, default=None, help="Timeout in seconds.")
        parser.add_argument("-rlimit", "--robinlimit", dest="rlimit", type=int, default=100, help="Round robin iterations.")
        parser.add_argument("-rrange", "--robinRange", dest="rrange", type=int, default=2, help="Round robin range.")
        parser.add_argument("-r", "--robin", dest="robin", action="store_true", help="Round robin.")
        parser.add_argument("-slimit", "--solverlimit", dest="slimit", type=int, default=5, help="Maximum number of optimization iterations.")

        ns = parser.parse_args(self._args)
        self.filename = ns.file
        self.verbose = bool(ns.verb)
        if ns.time is not None:
            self.timeout = int(ns.time) * 1000
        self.roundRobinIterationsLimit = int(ns.rlimit)
        self.roundRobinRange = int(ns.rrange)
        self.roundRobinFlag = bool(ns.robin)
        self.solverLimit = int(ns.slimit)
