
import json

from fraudlens.api.schemas import TransactionIn
from fraudlens.streaming import kafka_consumer as kc
from fraudlens.streaming.kafka_common import TOPIC_ALERTS, TOPIC_PREDICTIONS, TOPIC_TRANSACTIONS
from fraudlens.streaming.kafka_producer import event_to_message, publish


def make_event(i=1, source="C1"):
    return TransactionIn(transaction_id=i, step=700, type="TRANSFER", amount=100.0, source_account=source,
                         destination_account="C2", old_balance_orig=500.0, new_balance_orig=400.0,
                         old_balance_dest=0.0, new_balance_dest=100.0)


class FakeProducer:
    def __init__(self):
        self.sent, self.flushed = [], False

    def produce(self, topic, key=None, value=None):
        self.sent.append((topic, key, value))

    def poll(self, t):
        pass

    def flush(self):
        self.flushed = True


class FakeMsg:
    def __init__(self, value):
        self._v = value

    def value(self):
        return self._v

    def error(self):
        return None


class FakeConsumer:
    def __init__(self, msgs):
        self.msgs, self.commits = list(msgs), []

    def poll(self, t):
        return self.msgs.pop(0) if self.msgs else None

    def commit(self, message=None, asynchronous=False):
        self.commits.append(message)


class FakeResponse:
    def __init__(self, code, body=None):
        self.status_code, self._b, self.text = code, body or {}, ""

    def json(self):
        return self._b


class FakeHttp:
    def __init__(self, levels):
        self.levels, self.calls = list(levels), 0

    def post(self, url, json=None):
        self.calls += 1
        lv = self.levels.pop(0)
        return FakeResponse(200, {"transaction_id": json["transaction"]["transaction_id"], "level": lv})


def test_message_key_is_source_account():
    key, value = event_to_message(make_event(7, source="C99"))
    assert key == "C99" and json.loads(value)["transaction_id"] == 7


def test_publish_sends_all_to_transactions_topic():
    prod = FakeProducer()
    assert publish(prod, [make_event(i) for i in range(5)]) == 5
    assert prod.flushed and all(t == TOPIC_TRANSACTIONS for t, _, _ in prod.sent)


def test_consumer_routes_results_and_alerts():
    msgs = [FakeMsg(event_to_message(make_event(i))[1]) for i in range(3)]
    consumer, prod = FakeConsumer(msgs), FakeProducer()
    res = kc.run(consumer, prod, FakeHttp(["Faible", "Élevé", "Modéré"]), max_messages=3, idle_timeout=1)
    assert res["messages"] == 3 and res["echecs"] == 0 and len(consumer.commits) == 3
    topics = [t for t, _, _ in prod.sent]
    assert topics.count(TOPIC_PREDICTIONS) == 3 and topics.count(TOPIC_ALERTS) == 2   # Faible : pas d'alerte


def test_consumer_counts_api_errors_and_keeps_going():
    class Http422:
        def post(self, url, json=None):
            return FakeResponse(422)

    consumer = FakeConsumer([FakeMsg(event_to_message(make_event(1))[1])])
    res = kc.run(consumer, FakeProducer(), Http422(), max_messages=1, idle_timeout=1)
    assert res["echecs"] == 1 and res["messages"] == 1
