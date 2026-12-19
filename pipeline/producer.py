"""Fetch matches from a source and publish them to the matches topic.

    python -m pipeline.producer --source football-data-org --season 2026-2027
    python -m pipeline.producer --source football-data-co-uk --season 2025-2026 --leagues premier-league
    python -m pipeline.producer --source football-data-org --loop --interval 600
"""
import argparse
import logging
import signal
import time
from typing import Dict, Optional, Sequence

from confluent_kafka import Producer

from . import config
from .kafka_io import ensure_topics, make_producer
from .schema import InvalidRecord
from .sources import SOURCES, Source, SourceError, get_source

log = logging.getLogger("pipeline.producer")


class MatchPublisher:
    def __init__(self, producer: Producer, topic: str = config.MATCHES_TOPIC) -> None:
        self.producer = producer
        self.topic = topic
        # key -> content hash of the last version sent, so a polling loop only
        # publishes matches whose data actually changed.
        self._sent: Dict[str, str] = {}
        self.failed = 0

    def _on_delivery(self, err, msg) -> None:
        if err is not None:
            self.failed += 1
            key = msg.key().decode() if msg.key() else None
            self._sent.pop(key, None)  # resend on the next poll
            log.error("delivery failed for %s: %s", key, err)

    def publish(self, source: Source, leagues: Sequence[str], season: str) -> Dict[str, int]:
        counts = {"published": 0, "unchanged": 0, "invalid": 0}
        for league in leagues:
            if not source.supports(league):
                log.warning("%s does not cover %s; skipping", source.name, league)
                continue
            try:
                for rec in source.fetch(league, season):
                    try:
                        rec.validate()
                    except InvalidRecord as exc:
                        counts["invalid"] += 1
                        log.warning("invalid record %s: %s", rec.key, exc)
                        continue
                    digest = rec.content_hash()
                    if self._sent.get(rec.key) == digest:
                        counts["unchanged"] += 1
                        continue
                    self.producer.produce(
                        self.topic,
                        key=rec.key.encode(),
                        value=rec.to_json(),
                        headers={"source": source.name, "league": league},
                        on_delivery=self._on_delivery,
                    )
                    self._sent[rec.key] = digest
                    counts["published"] += 1
                    self.producer.poll(0)
            except SourceError as exc:
                log.error("%s %s %s: %s", source.name, league, season, exc)
        self.producer.flush(30)
        return counts


def run(
    source_name: str,
    leagues: Sequence[str],
    season: str,
    loop: bool = False,
    interval: int = 600,
    with_details: bool = False,
    create_topics: bool = True,
    producer: Optional[Producer] = None,
) -> None:
    kwargs = {"with_details": True} if source_name == "fotmob" and with_details else {}
    source = get_source(source_name, **kwargs)
    if create_topics:
        ensure_topics()
    publisher = MatchPublisher(producer or make_producer())

    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    while True:
        counts = publisher.publish(source, leagues, season)
        log.info("%s %s: %s (delivery failures so far: %d)", source_name, season, counts, publisher.failed)
        if not loop or stop["flag"]:
            break
        deadline = time.monotonic() + interval
        while time.monotonic() < deadline and not stop["flag"]:
            time.sleep(1)
        if stop["flag"]:
            break


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=sorted(SOURCES), default="football-data-org")
    parser.add_argument("--leagues", nargs="+", choices=config.LEAGUES, default=list(config.LEAGUES))
    parser.add_argument("--season", default=config.current_season(), help="e.g. 2025-2026 (default: current)")
    parser.add_argument("--loop", action="store_true", help="keep polling the source")
    parser.add_argument("--interval", type=int, default=600, help="seconds between polls with --loop")
    parser.add_argument("--with-details", action="store_true", help="fotmob only: fetch per-match stats")
    parser.add_argument("--no-create-topics", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(
        args.source,
        args.leagues,
        args.season,
        loop=args.loop,
        interval=args.interval,
        with_details=args.with_details,
        create_topics=not args.no_create_topics,
    )


if __name__ == "__main__":
    main()
