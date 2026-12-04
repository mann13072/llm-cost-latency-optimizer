"""Single-ticket support backend with a simulated provider billing feed."""

import json
from contextlib import ExitStack
from dataclasses import replace
from uuid import uuid4

from llm_optimizer.adapters.base import AdapterRequest, AdapterResponse
from llm_optimizer.adapters.mock import MockProviderAdapter
from llm_optimizer.models import FeaturePolicy
from llm_optimizer.pilot import _mock_ticket_classifier_response, build_ticket_prompt_builder
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.store import TraceStore
from llm_optimizer.v1 import TicketClassifierV1Workflow


class DummyBillingProvider(MockProviderAdapter):
    """Keep usage in a provider-side ledger until reconciliation."""

    def __init__(self) -> None:
        super().__init__(response_fn=_mock_ticket_classifier_response, simulate_timing_without_sleep=True)
        self.ledger: dict[str, dict] = {}

    def invoke(self, request: AdapterRequest, *, timeout_s: float) -> AdapterResponse:
        response = super().invoke(request, timeout_s=timeout_s)
        if response.provider_request_id is None or response.raw_usage is None:
            raise RuntimeError("Simulated provider did not produce a billing record")
        self.ledger[response.provider_request_id] = response.raw_usage
        return replace(response, raw_usage=None)


def trace_dummy_ticket(text: str, confirmed_queue: str) -> dict:
    if not text.strip():
        raise ValueError("Ticket text must contain a customer message")
    ticket_id = f"ticket_{uuid4().hex[:12]}"
    policy = FeaturePolicy(feature_id="ticket_classifier", policy_version="dummy_baseline",
                           provider="mock", model="gpt-4o", prompt_version="ticket_v1_dynamic_prefix")
    provider = DummyBillingProvider()
    with ExitStack() as resources:
        store = TraceStore(":memory:")
        resources.callback(store.close)
        registry = PolicyRegistry(":memory:")
        resources.callback(registry.close)
        registry.register_policy(policy, activate=True)
        workflow = TicketClassifierV1Workflow(feature_id=policy.feature_id, registry=registry,
            store=store, prompt_builder=build_ticket_prompt_builder(), adapters={"mock": provider},
            default_policy=policy)
        resources.callback(workflow.close)
        result = workflow.classify_ticket(ticket_id=ticket_id, tenant_scope="demo",
            ticket_input={"ticket_id": ticket_id, "tenant_scope": "demo", "text": text})
        predicted = json.loads(result.output_text)["queue"]
        workflow.recorder.flush()
        for attempt in store.get_usage_for_task(ticket_id):
            workflow.ingest_billing_reconciliation(task_id=ticket_id, attempt_id=attempt.attempt_id,
                provider=attempt.provider, model=attempt.model, provider_request_id=attempt.provider_request_id,
                raw_usage=provider.ledger[attempt.provider_request_id])
        workflow.ingest_reviewer_label(ticket_id=ticket_id, is_correct=predicted == confirmed_queue,
            label_source="dummy_reviewer_input", metadata={"confirmed_queue": confirmed_queue})
        workflow.recorder.flush()
        bills = store.get_usage_for_task(ticket_id)
        review = store.get_latest_outcome_for_task(ticket_id)
        if not bills or any(b.cost_usd is None for b in bills) or review is None:
            raise RuntimeError("Ticket trace is incomplete")
        return {"data_source": "simulated_mock", "ticket_id": ticket_id, "predicted_queue": predicted,
                "confirmed_queue": review.metadata["confirmed_queue"], "matched": review.success,
                "confirmed_at_epoch_s": review.observed_at, "simulated_duration_ms": result.duration_ms,
                "simulated_cost_usd": sum(b.cost_usd for b in bills),
                "attempts": [{"attempt_id": b.attempt_id, "provider_request_id": b.provider_request_id,
                              "simulated_cost_usd": b.cost_usd} for b in bills]}
