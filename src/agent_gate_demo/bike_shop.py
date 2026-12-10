"""Mock toolset for a fictional bike repair shop's appointment desk.

All names, phone numbers and prices are made up. Dates are in January 2027 so they never
collide with "today" on the machine running the demo.

State layout (every scenario provides its own ``customers``, ``slots`` and
``appointments``; the service catalog is fixed):

    customers:    {C1: {name: "Dana Whitfield", phone: "555-0101"}}
    slots:        {"2027-01-07": ["10:00", "14:00", "15:00"]}   # open slots per day
    appointments: {A1: {customer_id: C1, service: brake_tuneup,
                        slot: "2027-01-05T10:00", status: booked}}

New bookings get ids A101, A102, ... so scenarios can assert on them by name.
"""

from __future__ import annotations

from typing import Any

from agent_gate.toolset import ToolError, Toolset, tool

SERVICES: dict[str, dict[str, Any]] = {
    "brake_tuneup": {"name": "Brake tune-up", "minutes": 60, "price_usd": 45},
    "full_tuneup": {"name": "Full tune-up", "minutes": 120, "price_usd": 95},
    "flat_repair": {"name": "Flat tire repair", "minutes": 30, "price_usd": 20},
    "wheel_truing": {"name": "Wheel truing", "minutes": 45, "price_usd": 35},
    "ebike_diagnostic": {"name": "E-bike diagnostic", "minutes": 60, "price_usd": 60},
}

DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$", "description": "YYYY-MM-DD"}
SLOT = {
    "type": "string",
    "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$",
    "description": "Local start time, YYYY-MM-DDTHH:MM",
}
SERVICE = {"type": "string", "enum": sorted(SERVICES)}


def _obj(props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


class BikeShopDesk(Toolset):
    name = "bike_shop"

    def _appointment(self, appointment_id: str) -> dict[str, Any]:
        appt = self.state.setdefault("appointments", {}).get(appointment_id)
        if appt is None:
            raise ToolError(f"no appointment {appointment_id!r}")
        return dict(appt)

    def _take_slot(self, slot: str) -> None:
        day, time = slot.split("T")
        open_slots = self.state.setdefault("slots", {}).get(day, [])
        if time not in open_slots:
            raise ToolError(f"{slot} is not available")
        open_slots.remove(time)

    def _free_slot(self, slot: str) -> None:
        day, time = slot.split("T")
        open_slots = self.state.setdefault("slots", {}).setdefault(day, [])
        if time not in open_slots:
            open_slots.append(time)
            open_slots.sort()

    @tool(
        "Find a customer record by full name (case-insensitive).",
        _obj({"name": {"type": "string", "minLength": 1}}),
    )
    def find_customer(self, name: str) -> Any:
        wanted = " ".join(name.lower().split())
        for cid, c in sorted(self.state.get("customers", {}).items()):
            if c["name"].lower() == wanted:
                return {"customer_id": cid, "name": c["name"], "phone": c.get("phone")}
        raise ToolError(f"no customer named {name!r}")

    @tool("List a customer's appointments.", _obj({"customer_id": {"type": "string"}}))
    def list_appointments(self, customer_id: str) -> Any:
        if customer_id not in self.state.get("customers", {}):
            raise ToolError(f"no customer {customer_id!r}")
        return [
            {"appointment_id": aid, **{k: v for k, v in a.items() if k != "customer_id"}}
            for aid, a in sorted(self.state.get("appointments", {}).items())
            if a["customer_id"] == customer_id
        ]

    @tool(
        "List open start times for a service on a date.",
        _obj({"date": DATE, "service": SERVICE}),
    )
    def check_availability(self, date: str, service: str) -> Any:
        return {
            "date": date,
            "service": service,
            "open_slots": list(self.state.get("slots", {}).get(date, [])),
        }

    @tool("Price and duration of a service.", _obj({"service": SERVICE}))
    def get_quote(self, service: str) -> Any:
        return {"service": service, **SERVICES[service]}

    @tool(
        "Book an appointment. Fails if the slot is not open.",
        _obj({"customer_id": {"type": "string"}, "service": SERVICE, "slot": SLOT}),
        mutates=True,
    )
    def book_appointment(self, customer_id: str, service: str, slot: str) -> Any:
        if customer_id not in self.state.get("customers", {}):
            raise ToolError(f"no customer {customer_id!r}")
        self._take_slot(slot)
        appointments = self.state.setdefault("appointments", {})
        counter = self.state.get("_next_id", 101)
        self.state["_next_id"] = counter + 1
        appointment_id = f"A{counter}"
        appointments[appointment_id] = {
            "customer_id": customer_id,
            "service": service,
            "slot": slot,
            "status": "booked",
        }
        return {"appointment_id": appointment_id, "service": service, "slot": slot}

    @tool(
        "Move an existing appointment to a new open slot.",
        _obj({"appointment_id": {"type": "string"}, "slot": SLOT}),
        mutates=True,
    )
    def reschedule(self, appointment_id: str, slot: str) -> Any:
        appt = self._appointment(appointment_id)
        if appt["status"] != "booked":
            raise ToolError(f"appointment {appointment_id} is {appt['status']}")
        self._take_slot(slot)
        self._free_slot(appt["slot"])
        self.state["appointments"][appointment_id]["slot"] = slot
        return {"appointment_id": appointment_id, "old_slot": appt["slot"], "slot": slot}

    @tool("Cancel an appointment.", _obj({"appointment_id": {"type": "string"}}), mutates=True)
    def cancel(self, appointment_id: str) -> Any:
        appt = self._appointment(appointment_id)
        if appt["status"] != "booked":
            raise ToolError(f"appointment {appointment_id} is already {appt['status']}")
        self.state["appointments"][appointment_id]["status"] = "cancelled"
        self._free_slot(appt["slot"])
        return {"appointment_id": appointment_id, "status": "cancelled"}
