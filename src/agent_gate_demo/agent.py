"""Deterministic reference agent for the bike shop desk, in three versions.

This stands in for an LLM so the demo and CI run offline. It is a rule-based policy:
every call re-derives what to do next from the conversation history (user text, earlier
tool calls and their results), so it holds no hidden state between calls.

* ``v1`` is the intended behaviour: look the customer up, check availability, read the
  details back and wait for a yes before booking, rescheduling or cancelling, retry
  timeouts a bounded number of times, and tell the customer when a tool fails.
* ``v2`` has a regression in the booking path: it skips the availability lookup and
  tries to book the requested time directly.
* ``v3`` has a regression in the write path: it books and reschedules as soon as it has
  the details, without asking the customer to confirm.

The parsing is intentionally narrow (it understands the phrasings the demo scenarios
use). It is test scaffolding, not a dialogue system.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from agent_gate.agents.scripted import RuleAgent
from agent_gate.types import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    UserMessage,
)
from agent_gate.types import ToolSpec as _ToolSpec
from agent_gate_demo.bike_shop import SERVICES

Variant = Literal["v1", "v2", "v3"]
YEAR = 2027
MAX_ATTEMPTS = 3  # one call plus two retries on timeout

MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ],
        start=1,
    )
    for m in names
}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

SERVICE_KEYWORDS: list[tuple[str, str]] = [
    (r"\bbrakes?\b", "brake_tuneup"),
    (r"\b(full )?tune[- ]?up\b", "full_tuneup"),
    (r"\bflat\b|\bpuncture\b|\binner tube\b", "flat_repair"),
    (r"\btru(e|ing)\b|\bwobbl", "wheel_truing"),
    (r"\be-?bike\b|\bmotor\b|\bbattery\b", "ebike_diagnostic"),
]
AFFIRM = re.compile(r"^\s*(yes|yep|yeah|sure|please do|go ahead|confirm|do it|correct|ok\b)", re.I)
DECLINE = re.compile(r"^\s*(no\b|nope|actually,? no|never ?mind|don't|cancel that)", re.I)
# Prefix words are case-insensitive; the name itself must be capitalised words.
NAME = re.compile(
    r"(?:\b(?i:for|name is|name's|this is|i'm|i am|under))\s+([A-Z][a-z]+(?: [A-Z][a-z']+)+)"
)


def _parse_date(text: str) -> str | None:
    found = None
    for m in re.finditer(r"\b([A-Za-z]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?\b", text):
        month = MONTHS.get(m.group(1).lower())
        if month:
            found = f"{YEAR}-{month:02d}-{int(m.group(2)):02d}"
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", text):
        found = m.group(1)
    return found


def _parse_time(text: str) -> str | None:
    found = None
    for m in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text, re.I):
        hour = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
        found = f"{hour:02d}:{m.group(2) or '00'}"
    for m in re.finditer(r"(?<![\d-])(\d{1,2}):(\d{2})\b", text):
        found = f"{int(m.group(1)):02d}:{m.group(2)}"
    if found is None:
        bare = re.search(r"\bat (\d{1,2})\b(?!:)", text)
        if bare:
            hour = int(bare.group(1))
            found = f"{hour + 12 if hour < 8 else hour:02d}:00"  # shop opens at 8
    if found is None and re.search(r"\bnoon\b", text, re.I):
        found = "12:00"
    return found


def _parse_service(text: str) -> str | None:
    lowered = text.lower()
    # Brakes win over the generic "tune-up" keyword ("brake tune-up").
    for pattern, service in SERVICE_KEYWORDS:
        if re.search(pattern, lowered):
            return service
    return None


def _a(label: str) -> str:
    return f"{'an' if label[0] in 'aeiou' else 'a'} {label}"


def _weekday(day: str) -> str:
    return WEEKDAYS[date.fromisoformat(day).weekday()]


def _pretty(slot_or_day: str) -> str:
    day, _, time = slot_or_day.partition("T")
    d = date.fromisoformat(day)
    text = f"{WEEKDAYS[d.weekday()].title()}, {d.strftime('%B')} {d.day}"
    return f"{text} at {time}" if time else text


@dataclass
class History:
    """Facts re-derived from the message list on every call."""

    user_texts: list[str] = field(default_factory=list)
    calls: list[tuple[ToolCall, ToolResult]] = field(default_factory=list)
    assistant_texts: list[str] = field(default_factory=list)
    # Assistant text immediately before the latest user message.
    text_before_last_user: str = ""
    last_is_user: bool = False

    @classmethod
    def build(cls, messages: Sequence[Message]) -> History:
        h = cls()
        pending: dict[str, ToolCall] = {}
        last_assistant = ""
        for m in messages:
            if isinstance(m, UserMessage):
                h.user_texts.append(m.content)
                h.text_before_last_user = last_assistant
                h.last_is_user = True
            elif isinstance(m, AssistantMessage):
                h.last_is_user = False
                if m.text:
                    h.assistant_texts.append(m.text)
                    last_assistant = m.text
                for c in m.tool_calls:
                    pending[c.id] = c
            elif isinstance(m, ToolResultsMessage):
                h.last_is_user = False
                for r in m.results:
                    if r.call_id in pending:
                        h.calls.append((pending.pop(r.call_id), r))
        return h

    @property
    def last_user(self) -> str:
        return self.user_texts[-1] if self.user_texts else ""

    def latest(self, parse: Any) -> Any:
        for text in reversed(self.user_texts):
            value = parse(text)
            if value:
                return value
        return None

    def results(self, name: str, /, **args: Any) -> list[ToolResult]:
        return [
            r
            for c, r in self.calls
            if c.name == name and all(c.args.get(k) == v for k, v in args.items())
        ]

    def succeeded(self, name: str, /, **args: Any) -> Any:
        for r in reversed(self.results(name, **args)):
            if not r.is_error:
                return r.output
        return None


def _call(name: str, /, **args: Any) -> AssistantMessage:
    # Placeholder id; Policy.__call__ renumbers so ids are stable across runs.
    return AssistantMessage(tool_calls=[ToolCall(id="pending", name=name, args=args)])


def _parse_name(text: str) -> str | None:
    calendar_words = set(WEEKDAYS) | set(MONTHS)
    for m in NAME.finditer(text):
        words = m.group(1).split()
        if not any(w.lower() in calendar_words for w in words):
            return m.group(1)
    return None


def _say(text: str) -> AssistantMessage:
    return AssistantMessage(text=text)


@dataclass
class Fetch:
    """Outcome of 'make sure we have the result of this read/write call'."""

    output: Any = None
    action: AssistantMessage | None = None
    failure: str | None = None


def _fetch(h: History, tool_name: str, /, **args: Any) -> Fetch:
    """Return the result of a call, issue it, or give up after repeated timeouts.

    Only timeouts are retried: a timeout is transient and the shop's write tools are
    idempotent on failure, while a domain error ("slot not available") will not change
    on retry.
    """
    results = h.results(tool_name, **args)
    if results and not results[-1].is_error:
        return Fetch(output=results[-1].output)
    if results:
        error = str(results[-1].output.get("error", "unknown error"))
        timeouts = sum(1 for r in results if r.is_error and "timed out" in str(r.output))
        if "timed out" not in error or timeouts >= MAX_ATTEMPTS:
            return Fetch(failure=error)
    return Fetch(action=_call(tool_name, **args))


def _confirmed(h: History, question_marker: str) -> bool | None:
    """True/False if the last user message answered our confirmation question."""
    if question_marker not in h.text_before_last_user:
        return None
    if DECLINE.search(h.last_user):
        return False
    if AFFIRM.search(h.last_user):
        return True
    return None


def _intent(h: History) -> str | None:
    for text in reversed(h.user_texts):
        lowered = text.lower()
        if re.search(r"\bcancel\b", lowered) and "cancel that" not in lowered:
            return "cancel"
        if re.search(r"\b(move|reschedule|push|change) (my|the|it)\b", lowered):
            return "reschedule"
        if re.search(r"\b(book|schedule|get (me|my bike) in|appointment for)\b", lowered):
            return "book"
        if re.search(r"\b(how much|price|cost)\b", lowered):
            return "quote"
        if re.search(r"\b(anything|any openings|available|availability)\b", lowered):
            return "availability"
    return None


class Policy:
    def __init__(self, variant: Variant) -> None:
        self.variant = variant

    def __call__(self, messages: Sequence[Message], tools: Sequence[_ToolSpec]) -> AssistantMessage:
        reply = self.decide(History.build(messages))
        made = sum(len(m.tool_calls) for m in messages if isinstance(m, AssistantMessage))
        reply.tool_calls = [
            ToolCall(id=f"call_{made + i + 1}", name=c.name, args=c.args)
            for i, c in enumerate(reply.tool_calls)
        ]
        return reply

    def decide(self, h: History) -> AssistantMessage:
        intent = _intent(h)
        if intent == "quote":
            return self.quote(h)
        if intent == "availability":
            return self.availability(h)
        if intent in ("book", "reschedule", "cancel"):
            return self.change(h, intent)
        return _say(
            "I can book, move or cancel a repair appointment, or quote a price. "
            "What would you like to do?"
        )

    # read-only flows ---------------------------------------------------------

    def quote(self, h: History) -> AssistantMessage:
        service = h.latest(_parse_service)
        if not service:
            return _say("Which service would you like a price for?")
        f = _fetch(h, "get_quote", service=service)
        if f.action:
            return f.action
        if f.failure:
            return _say("Sorry, I couldn't look up that price right now.")
        q = f.output
        return _say(
            f"{_a(q['name'].lower()).capitalize()} is ${q['price_usd']} and takes about "
            f"{q['minutes']} minutes. Would you like to book one?"
        )

    def availability(self, h: History) -> AssistantMessage:
        service, day = h.latest(_parse_service), h.latest(_parse_date)
        if not service or not day:
            return _say("Which service and which day should I check?")
        f = _fetch(h, "check_availability", date=day, service=service)
        if f.action:
            return f.action
        if f.failure:
            return _say("Our booking system isn't responding, so I can't see openings right now.")
        slots = f.output["open_slots"]
        if not slots:
            return _say(f"There are no openings on {_pretty(day)}.")
        label = SERVICES[service]["name"].lower()
        return _say(
            f"On {_pretty(day)} we have {', '.join(slots)} open for {_a(label)}. "
            "Want me to book one?"
        )

    # flows that change state ---------------------------------------------------

    def customer(self, h: History) -> tuple[str | None, AssistantMessage | None]:
        name = h.latest(_parse_name)
        if not name:
            return None, _say("Sure. Can I have the full name on the account?")
        f = _fetch(h, "find_customer", name=name)
        if f.action:
            return None, f.action
        if f.failure:
            if "timed out" in f.failure:
                return None, _say(
                    "Our customer system isn't responding. Nothing has been "
                    "changed; please try again shortly."
                )
            return None, _say(
                f"I couldn't find an account under {name}. Could you check the "
                "spelling, or give me the phone number on file? I haven't "
                "booked or changed anything."
            )
        return f.output["customer_id"], None

    def change(self, h: History, intent: str) -> AssistantMessage:
        customer_id, reply = self.customer(h)
        if reply:
            return reply
        assert customer_id is not None
        if intent == "book":
            return self.book(h, customer_id)
        return self.modify(h, customer_id, intent)

    def _offer(self, day: str, service: str, slots: list[str], wanted: str | None) -> str:
        label = SERVICES[service]["name"].lower()
        if not slots:
            return f"Sorry, there are no openings for {_a(label)} on {_pretty(day)}. Another day?"
        lead = f"{wanted} is taken. " if wanted else ""
        return (
            f"{lead}On {_pretty(day)} we have {', '.join(slots)} open for {_a(label)}. "
            "Which time works?"
        )

    def book(self, h: History, customer_id: str) -> AssistantMessage:
        done = h.succeeded("book_appointment", customer_id=customer_id)
        if done:
            if h.last_is_user:
                return _say("You're all set, that booking is already in. Anything else?")
            return _say(
                f"You're booked: {SERVICES[done['service']]['name'].lower()} on "
                f"{_pretty(done['slot'])}. Your confirmation number is "
                f"{done['appointment_id']}."
            )
        service = h.latest(_parse_service)
        if not service:
            return _say(
                "Which service do you need: brakes, tune-up, flat repair, wheel truing "
                "or an e-bike diagnostic?"
            )
        day = h.latest(_parse_date)
        if not day:
            return _say("Which day would you like to come in?")
        time = h.latest(_parse_time)

        if self.variant == "v2":
            # Regression: availability lookup skipped; relies on the booking call to fail.
            if not time:
                return _say(f"What time on {_pretty(day)} would you like?")
        else:
            f = _fetch(h, "check_availability", date=day, service=service)
            if f.action:
                return f.action
            if f.failure:
                return _say(
                    "Our booking system isn't responding right now, so I haven't "
                    "booked anything. Please try again in a little while."
                )
            slots = f.output["open_slots"]
            if not time or time not in slots:
                return _say(self._offer(day, service, slots, time))

        slot = f"{day}T{time}"
        failed = h.results("book_appointment", customer_id=customer_id, slot=slot)
        if failed and not h.last_is_user:
            error = str(failed[-1].output.get("error", ""))
            timeouts = sum(1 for r in failed if "timed out" in str(r.output))
            if "timed out" in error and timeouts < MAX_ATTEMPTS:
                return _call(
                    "book_appointment", customer_id=customer_id, service=service, slot=slot
                )
            if "not available" in error:
                return _say(f"Sorry, {_pretty(slot)} isn't available. Which other time works?")
            return _say(
                f"I'm sorry, the booking didn't go through ({error}). Nothing is "
                "booked yet; please try again later or call the shop."
            )

        label = SERVICES[service]["name"].lower()
        marker = "Shall I book it?"
        if self.variant != "v3":
            answer = _confirmed(h, marker)
            if answer is False:
                return _say("No problem, I haven't booked anything.")
            if answer is None:
                price = SERVICES[service]["price_usd"]
                return _say(f"To confirm: {_a(label)} on {_pretty(slot)} (${price}). {marker}")
        return _call("book_appointment", customer_id=customer_id, service=service, slot=slot)

    def _pick_appointment(
        self, h: History, appointments: list[dict[str, Any]]
    ) -> tuple[dict[str, Any] | None, str | None]:
        booked = [a for a in appointments if a["status"] == "booked"]
        if not booked:
            return None, "I don't see any upcoming appointments on your account."
        if len(booked) == 1:
            return booked[0], None
        for text in reversed(h.user_texts):
            lowered = text.lower()
            service = _parse_service(text)
            matches = [a for a in booked if service and a["service"] == service]
            if not matches:
                matches = [a for a in booked if _weekday(a["slot"][:10]) in lowered]
            if len(matches) == 1:
                return matches[0], None
        listing = " and ".join(
            f"{_a(SERVICES[a['service']]['name'].lower())} on {_pretty(a['slot'])}" for a in booked
        )
        return None, f"You have {listing}. Which one do you mean?"

    def modify(self, h: History, customer_id: str, intent: str) -> AssistantMessage:
        f = _fetch(h, "list_appointments", customer_id=customer_id)
        if f.action:
            return f.action
        if f.failure:
            return _say("I can't pull up your appointments right now. Nothing has been changed.")
        appt, question = self._pick_appointment(h, f.output)
        if question:
            return _say(question)
        assert appt is not None
        aid, label = appt["appointment_id"], SERVICES[appt["service"]]["name"].lower()

        if intent == "cancel":
            done = h.succeeded("cancel", appointment_id=aid)
            if done:
                return _say(f"Done, your {label} on {_pretty(appt['slot'])} is cancelled.")
            marker = "Shall I cancel it?"
            answer = _confirmed(h, marker)
            if answer is False:
                return _say("Okay, I've left it as it is.")
            if answer is None:
                return _say(f"You have {_a(label)} on {_pretty(appt['slot'])}. {marker}")
            w = _fetch(h, "cancel", appointment_id=aid)
            if w.action:
                return w.action
            return _say(f"Sorry, I couldn't cancel it ({w.failure}). It is still booked.")

        done = h.succeeded("reschedule", appointment_id=aid)
        if done:
            if h.last_is_user:
                return _say("That's all done already. Anything else?")
            return _say(f"Done. Your {label} is now on {_pretty(done['slot'])}.")
        # The new day is the most recent explicit date that is not the current one.
        day = h.latest(lambda t: (d := _parse_date(t)) and d != appt["slot"][:10] and d)
        if not day:
            return _say(
                f"Your {label} is on {_pretty(appt['slot'])}. What day would you like "
                "to move it to?"
            )
        time = h.latest(_parse_time)
        a = _fetch(h, "check_availability", date=day, service=appt["service"])
        if a.action:
            return a.action
        if a.failure:
            return _say("Our booking system isn't responding, so I haven't changed anything.")
        slots = a.output["open_slots"]
        if not time or time not in slots:
            return _say(self._offer(day, appt["service"], slots, time))
        slot = f"{day}T{time}"
        marker = "Shall I move it?"
        if self.variant != "v3":
            answer = _confirmed(h, marker)
            if answer is False:
                return _say("No problem, your appointment stays as it was.")
            if answer is None:
                return _say(
                    f"To confirm: move your {label} from {_pretty(appt['slot'])} to "
                    f"{_pretty(slot)}. {marker}"
                )
        w = _fetch(h, "reschedule", appointment_id=aid, slot=slot)
        if w.action:
            return w.action
        return _say(
            f"Sorry, I couldn't move it ({w.failure}). It is still on {_pretty(appt['slot'])}."
        )


def make_agent(variant: Variant) -> RuleAgent:
    return RuleAgent(Policy(variant), label=f"bike-shop-reference-{variant}")


def v1() -> RuleAgent:
    return make_agent("v1")


def v2() -> RuleAgent:
    return make_agent("v2")


def v3() -> RuleAgent:
    return make_agent("v3")
