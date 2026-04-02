from __future__ import annotations

import os

import psutil

from ollama_benchmark.models import SystemStats


class SystemStatsCollector:
    def __init__(self) -> None:
        self._process = psutil.Process(os.getpid())

    def snapshot(self) -> SystemStats:
        mem_info = self._process.memory_info()
        rss_mb = mem_info.rss / (1024 ** 2)
        cpu = psutil.cpu_percent(interval=None)
        mem_percent = psutil.virtual_memory().percent
        return SystemStats(
            rss_mb_before=rss_mb,
            rss_mb_after=rss_mb,
            cpu_percent=cpu,
            memory_percent=mem_percent,
        )
