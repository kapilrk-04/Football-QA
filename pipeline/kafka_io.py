import logging
from typing import Any, Dict

from confluent_kafka import Consumer, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from . import config

log = logging.getLogger(__name__)


def make_producer(bootstrap: str = config.KAFKA_BOOTSTRAP_SERVERS, **overrides: Any) -> Producer:
    conf: Dict[str, Any] = {
        "bootstrap.servers": bootstrap,
        "client.id": "football-qa-producer",
        "enable.idempotence": True,  # no duplicates on retry, per-partition order kept
        "acks": "all",
        "compression.type": "lz4",
        "linger.ms": 50,
    }
    conf.update(overrides)
    return Producer(conf)


def make_consumer(
    group: str = config.CONSUMER_GROUP,
    bootstrap: str = config.KAFKA_BOOTSTRAP_SERVERS,
    **overrides: Any,
) -> Consumer:
    conf: Dict[str, Any] = {
        "bootstrap.servers": bootstrap,
        "group.id": group,
        "client.id": "football-qa-sqlite-sink",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,  # commit only after the DB transaction succeeds
    }
    conf.update(overrides)
    return Consumer(conf)


def ensure_topics(bootstrap: str = config.KAFKA_BOOTSTRAP_SERVERS) -> None:
    """Create the topics if they are missing. Safe to call on every start."""
    admin = AdminClient({"bootstrap.servers": bootstrap})
    wanted = [
        # Compacted: the topic keeps the latest state of every match forever,
        # so a new consumer group can rebuild the DB from scratch.
        NewTopic(
            config.MATCHES_TOPIC,
            num_partitions=config.TOPIC_PARTITIONS,
            replication_factor=config.TOPIC_REPLICATION,
            config={"cleanup.policy": "compact"},
        ),
        NewTopic(
            config.DLQ_TOPIC,
            num_partitions=1,
            replication_factor=config.TOPIC_REPLICATION,
            config={"retention.ms": str(14 * 24 * 3600 * 1000)},
        ),
    ]
    existing = set(admin.list_topics(timeout=10).topics)
    missing = [t for t in wanted if t.topic not in existing]
    if not missing:
        return
    for topic, future in admin.create_topics(missing).items():
        try:
            future.result()
            log.info("created topic %s", topic)
        except KafkaException as exc:
            if "TOPIC_ALREADY_EXISTS" not in str(exc):
                raise
