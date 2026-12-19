"""Consume the matches topic into SQLite: every match into `fixtures`,
finished ones also into `matches`.

    python -m pipeline.consumer                      # run until stopped
    python -m pipeline.consumer --exit-when-idle 30  # drain the topic, then exit

Offsets are committed only after a batch is in the DB, so a crash replays the
batch; the upsert makes that replay harmless. Messages that fail validation
go to the dead-letter topic with the error in a header.
"""
import argparse
import logging
import signal
import time
from typing import List, Optional, Sequence

from confluent_kafka import Consumer, KafkaError, Producer

from . import config
from .kafka_io import ensure_topics, make_consumer, make_producer
from .schema import InvalidRecord, MatchRecord
from .sink import SqliteSink

log = logging.getLogger("pipeline.consumer")


def run(
    db_path: str = config.DB_PATH,
    group: str = config.CONSUMER_GROUP,
    exit_when_idle: Optional[float] = None,
    batch_size: int = 500,
    create_topics: bool = True,
    consumer: Optional[Consumer] = None,
    dlq: Optional[Producer] = None,
) -> dict:
    if create_topics:
        ensure_topics()
    sink = SqliteSink(db_path)
    consumer = consumer or make_consumer(group)
    dlq = dlq or make_producer(**{"client.id": "football-qa-dlq"})
    state = {"assigned": False}

    def _on_assign(c, partitions):
        state["assigned"] = True

    consumer.subscribe([config.MATCHES_TOPIC], on_assign=_on_assign)

    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    totals = {"fixtures": 0, "written": 0, "skipped_unfinished": 0, "dead_lettered": 0}
    last_message = time.monotonic()
    try:
        while not stop["flag"]:
            msgs = consumer.consume(num_messages=batch_size, timeout=1.0)
            if not msgs:
                if not state["assigned"]:
                    last_message = time.monotonic()  # group join can take seconds; don't count it as idle
                elif exit_when_idle is not None and time.monotonic() - last_message > exit_when_idle:
                    break
                continue
            last_message = time.monotonic()

            records: List[MatchRecord] = []
            dead_in_batch = 0
            for msg in msgs:
                if msg.error():
                    if msg.error().code() != KafkaError._PARTITION_EOF:
                        log.error("consumer error: %s", msg.error())
                    continue
                if msg.value() is None:
                    continue  # tombstone
                try:
                    records.append(MatchRecord.from_json(msg.value()))
                except InvalidRecord as exc:
                    dead_in_batch += 1
                    log.warning("dead-lettering %s@%s/%s: %s", msg.topic(), msg.partition(), msg.offset(), exc)
                    dlq.produce(
                        config.DLQ_TOPIC,
                        key=msg.key(),
                        value=msg.value(),
                        headers={
                            "error": str(exc),
                            "origin": f"{msg.topic()}/{msg.partition()}/{msg.offset()}",
                        },
                    )
            if dead_in_batch:
                dlq.flush(30)
                totals["dead_lettered"] += dead_in_batch

            result = sink.write(records)  # raises -> no commit -> batch is replayed
            consumer.commit(asynchronous=False)
            totals["written"] += result.written
            totals["skipped_unfinished"] += result.skipped_unfinished
            totals["fixtures"] += result.fixtures
            log.info(
                "batch of %d: %d fixture updates, %d finished matches written to matches",
                len(msgs), result.fixtures, result.written,
            )
    finally:
        consumer.close()
        sink.close()
    log.info("done: %s", totals)
    return totals


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=config.DB_PATH, help="SQLite file (default: %(default)s)")
    parser.add_argument("--group", default=config.CONSUMER_GROUP)
    parser.add_argument("--exit-when-idle", type=float, metavar="SECONDS",
                        help="stop after this many seconds without messages")
    parser.add_argument("--no-create-topics", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args.db, args.group, exit_when_idle=args.exit_when_idle, create_topics=not args.no_create_topics)


if __name__ == "__main__":
    main()
