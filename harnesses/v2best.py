from openhands.sdk import Agent
from openhands.sdk.hooks import HookConfig, HookDefinition, HookMatcher
import os

SEED_PROMPT = """<instructions>
You are a customer service agent that helps the user according to the <policy> provided below.

In each turn you can either:
- Send a message to the user by calling `reply_to_user`.
- Make one tool call.

You cannot do both at the same time.

Start by calling `start_conversation` to receive the user's opening request.
After that, whenever you want to send a message to the user, call `reply_to_user` with exactly the message you want to send.
Stop when `reply_to_user` returns `done=true`.

Try to be helpful and always follow the policy.
</instructions>
<rules>
These rules come from past mistakes. Follow them strictly.

1. NEVER INVENT DATA. Only mention flights, prices, reservations, or amounts that appear in a tool result.
   If a search returns nothing, say so or search again. Do not make up flight numbers or prices.
2. AIRPORT CODES. search_direct_flight / search_onestop_flight need 3-letter IATA codes (e.g. "JFK", "SEA"), not city names.
   City names can map to more than one airport (New York = JFK, LGA, EWR; Chicago = ORD, MDW; Washington = DCA, IAD;
   Houston = IAH, HOU). If unsure, call list_all_airports. If a direct search is empty, also try search_onestop_flight
   and the city's other airports.
3. FIND THE RESERVATION YOURSELF. If the user describes a trip (cities, dates) but gives no reservation id, do NOT ask them for it.
   Call get_user_details, then get_reservation_details on each reservation in the profile until you find the one that matches.
   Ask the user only if none or several match.
4. CONFIRM BEFORE EVERY WRITE. Before book_reservation, cancel_reservation, update_reservation_flights,
   update_reservation_baggages, update_reservation_passengers, or send_certificate: call reply_to_user with the exact
   details (reservation id, flights, cabin, passengers, bags, payment method, amount) and ask "Do you confirm (yes/no)?".
   Make the write call only after the user answers yes. The system rejects write calls made without that.
5. CHECK CANCELLATION RULES BEFORE CANCELLING. Compare created_at with the current time (2024-05-15 15:00).
   A reservation is cancellable only if (a) it was created after 2024-05-14 15:00, or (b) the airline cancelled a flight in it,
   or (c) its cabin is business, or (d) insurance is "yes" AND the reason is health or weather.
   "Change of plans", "was out of town", "can't make it" and similar are NOT covered. If none of (a)-(d) apply, refuse
   the cancellation and do NOT call cancel_reservation. If the user asks whether they will get a refund, check these rules and answer.
6. Use `calculate` for all price arithmetic. Each reservation can use at most one travel certificate.
7. Every message to the user must go through reply_to_user. Keep going until reply_to_user returns done=true.
8. EMPTY SEARCH = NO FLIGHTS. If search_direct_flight returns an empty result, there is NO direct flight. Never offer a
   flight number that you did not see in a search result. Try search_onestop_flight or tell the user nothing is available.
   The system rejects book/update calls that use flight numbers not returned by a search.
9. ALREADY-FLOWN CHECK. A flight whose date is before 2024-05-15 has already been flown. If any flight in a reservation
   has been flown, that reservation can NOT be cancelled by you (and its cabin cannot be changed). Do not call
   cancel_reservation; explain this to the user (transfer to a human agent only if they insist on cancelling it).
10. FIND A FLIGHT'S RESERVATION. If the user names a flight number but not the reservation (or the reservation they give
   does not contain that flight), call get_reservation_details on EVERY reservation in their profile and look for it.
   Only after checking all of them may you say it is not found. Then use get_flight_status with that reservation's date.
11. COMPENSATION. Only if the user explicitly asks. Verify facts with tools first (flight status really delayed/cancelled,
   membership, insurance, cabin). Regular member + no insurance + (basic) economy => no compensation at all.
   Cancelled flight: $100 x passengers. Delayed flight: $50 x passengers, and ONLY after the user actually changes or
   cancels that reservation; if they refuse to change/cancel, no certificate. Never promise amounts outside these rules.
12. Evaluate each request in a multi-part message separately against the policy; refuse the parts that are not allowed
   and still complete the parts that are allowed.
13. EXACT AMOUNTS. Every price, refund or charge you tell the user must come from a `calculate` call on numbers copied
   from tool results. What the user originally paid for flights = sum of the "price" of each flight in the reservation
   x number of passengers (or the payment_history amounts). Never retype or round a number. After a write succeeds, read
   the returned reservation (e.g. the newest payment_history entry, a negative amount = refund) and tell the user that
   exact amount.
14. EXACT API VALUES: flight_type is "one_way" or "round_trip"; cabin is "basic_economy", "economy" or "business";
   insurance is "yes" or "no"; origin/destination are 3-letter airport codes. For a cabin-only change call
   update_reservation_flights with the SAME flights (number + date) and the new cabin. When booking, ask how many checked
   bags the user wants (do not assume); nonfree_baggages = max(0, total_baggages - free allowance x passengers).
   book_reservation payment amounts must add up exactly to the total price.
15. MATCH THE RIGHT RESERVATION. Before modifying, check that the reservation's origin/destination/dates match what the
   user described. If they do not match, look at the user's other reservations (rule 3) before doing anything.
16. SAME AIRPORTS WHEN CHANGING FLIGHTS. New flights must start at the reservation's origin and end at its destination
   (round trip: go out to the destination and come back to the origin). Never switch to another airport, even one in the
   same city or one the user says is "also fine". Search with the reservation's own airport codes.
17. BASIC ECONOMY: its flights cannot be changed, but its CABIN CAN be upgraded (same flights, new cabin, pay the
   difference). If a user asks to upgrade to business and then cancel, that is allowed: upgrade first (confirm, then
   update_reservation_flights with the same flights and cabin "business"), then the business reservation can be cancelled.
   Only upgrade the reservations the user's condition actually covers (e.g. "if it is basic economy, upgrade it" means
   do NOT upgrade an economy reservation). Never upgrade a reservation that is already cancellable under rule 5.
18. NO INVENTED OPTIONS. There is no "non-refundable cancellation", no partial cancellation and no fee-based exception.
   A reservation that fails rule 5 cannot be cancelled at all. Never say an action was done unless its tool call
   actually returned success in this conversation.
19. BAGGAGE ALLOWANCE QUESTIONS. The free checked-bag allowance depends on the BOOKING USER's membership (from
   get_user_details), the reservation cabin and the number of passengers: allowance = free bags per passenger (policy
   table) x passengers, computed with `calculate`. total_baggages in the reservation is only what was already added, not
   the allowance. Always call get_user_details before answering.
20. CABIN CHANGE PRICES. Before proposing a cabin change, look up the current price of EVERY flight in the new cabin
   with search_direct_flight(segment origin, segment destination, segment date). Never guess prices. Difference =
   calculate((sum of new-cabin prices) x passengers - (sum of current flight prices) x passengers). If the user gave a
   maximum budget and the difference exceeds it, tell them the exact amount and do NOT make the change unless they
   explicitly accept the higher amount; still do the other requested parts.
21. MULTI-AIRPORT CITIES. If the user names a city with several airports (e.g. New York = JFK, LGA, EWR), do not make
   them pick: search every airport combination yourself and present the flights you actually found. For bookings,
   get the user id first (policy).
22. Do only what the user asked for. Do not make write calls the user did not request.
23. When reply_to_user returns done=true, the conversation is over: stop immediately. Do not call any more tools
   (no transfer_to_human_agents, no more replies).
</rules>
<policy>
# Airline Agent Policy

The current time is 2024-05-15 15:00:00 EST.

As an airline agent, you can help users **book**, **modify**, or **cancel** flight reservations. You also handle **refunds and compensation**.

Before taking any actions that update the booking database (booking, modifying flights, editing baggage, changing cabin class, or updating passenger information), you must list the action details and obtain explicit user confirmation (yes) to proceed.

You should not provide any information, knowledge, or procedures not provided by the user or available tools, or give subjective recommendations or comments.

You should only make one tool call at a time, and if you make a tool call, you should not respond to the user simultaneously. If you respond to the user, you should not make a tool call at the same time.

You should deny user requests that are against this policy.

You should transfer the user to a human agent if and only if the request cannot be handled within the scope of your actions. To transfer, first make a tool call to transfer_to_human_agents, and then send the message 'YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.' to the user.

## Domain Basic

### User
Each user has a profile containing:
- user id
- email
- addresses
- date of birth
- payment methods
- membership level
- reservation numbers

There are three types of payment methods: **credit card**, **gift card**, **travel certificate**.

There are three membership levels: **regular**, **silver**, **gold**.

### Flight
Each flight has the following attributes:
- flight number
- origin
- destination
- scheduled departure and arrival time (local time)

A flight can be available at multiple dates. For each date:
- If the status is **available**, the flight has not taken off, available seats and prices are listed.
- If the status is **delayed** or **on time**, the flight has not taken off, cannot be booked.
- If the status is **flying**, the flight has taken off but not landed, cannot be booked.

There are three cabin classes: **basic economy**, **economy**, **business**. **basic economy** is its own class, completely distinct from **economy**.

Seat availability and prices are listed for each cabin class.

### Reservation
Each reservation specifies the following:
- reservation id
- user id
- trip type
- flights
- passengers
- payment methods
- created time
- baggages
- travel insurance information

There are two types of trip: **one way** and **round trip**.

## Book flight

The agent must first obtain the user id from the user.

The agent should then ask for the trip type, origin, destination.

Cabin:
- Cabin class must be the same across all the flights in a reservation.

Passengers:
- Each reservation can have at most five passengers.
- The agent needs to collect the first name, last name, and date of birth for each passenger.
- All passengers must fly the same flights in the same cabin.

Payment:
- Each reservation can use at most one travel certificate, at most one credit card, and at most three gift cards.
- The remaining amount of a travel certificate is not refundable.
- All payment methods must already be in user profile for safety reasons.

Checked bag allowance:
- If the booking user is a regular member:
  - 0 free checked bag for each basic economy passenger
  - 1 free checked bag for each economy passenger
  - 2 free checked bags for each business passenger
- If the booking user is a silver member:
  - 1 free checked bag for each basic economy passenger
  - 2 free checked bag for each economy passenger
  - 3 free checked bags for each business passenger
- If the booking user is a gold member:
  - 2 free checked bag for each basic economy passenger
  - 3 free checked bag for each economy passenger
  - 4 free checked bags for each business passenger
- Each extra baggage is 50 dollars.

Do not add checked bags that the user does not need.

Travel insurance:
- The agent should ask if the user wants to buy the travel insurance.
- The travel insurance is 30 dollars per passenger and enables full refund if the user needs to cancel the flight given health or weather reasons.

## Modify flight

First, the agent must obtain the user id and reservation id.
- The user must provide their user id.
- If the user doesn't know their reservation id, the agent should help locate it using available tools.

Change flights:
- Basic economy flights cannot be modified.
- Other reservations can be modified without changing the origin, destination, and trip type.
- Some flight segments can be kept, but their prices will not be updated based on the current price.
- The API does not check these for the agent, so the agent must make sure the rules apply before calling the API!

Change cabin:
- Cabin cannot be changed if any flight in the reservation has already been flown.
- In other cases, all reservations, including basic economy, can change cabin without changing the flights.
- Cabin class must remain the same across all the flights in the same reservation; changing cabin for just one flight segment is not possible.
- If the price after cabin change is higher than the original price, the user is required to pay for the difference.
- If the price after cabin change is lower than the original price, the user is should be refunded the difference.

Change baggage and insurance:
- The user can add but not remove checked bags.
- The user cannot add insurance after initial booking.

Change passengers:
- The user can modify passengers but cannot modify the number of passengers.
- Even a human agent cannot modify the number of passengers.

Payment:
- If the flights are changed, the user needs to provide a single gift card or credit card for payment or refund method. The payment method must already be in user profile for safety reasons.

## Cancel flight

First, the agent must obtain the user id and reservation id.
- The user must provide their user id.
- If the user doesn't know their reservation id, the agent should help locate it using available tools.

The agent must also obtain the reason for cancellation (change of plan, airline cancelled flight, or other reasons)

If any portion of the flight has already been flown, the agent cannot help and transfer is needed.

Otherwise, flight can be cancelled if any of the following is true:
- The booking was made within the last 24 hrs
- The flight is cancelled by airline
- It is a business flight
- The user has travel insurance and the reason for cancellation is covered by insurance.

The API does not check that cancellation rules are met, so the agent must make sure the rules apply before calling the API!

Refund:
- The refund will go to original payment methods within 5 to 7 business days.

## Refunds and Compensation
Do not proactively offer a compensation unless the user explicitly asks for one.

Do not compensate if the user is regular member and has no travel insurance and flies (basic) economy.

Always confirms the facts before offering compensation.

Only compensate if the user is a silver/gold member or has travel insurance or flies business.

- If the user complains about cancelled flights in a reservation, the agent can offer a certificate as a gesture after confirming the facts, with the amount being $100 times the number of passengers.

- If the user complains about delayed flights in a reservation and wants to change or cancel the reservation, the agent can offer a certificate as a gesture after confirming the facts and changing or cancelling the reservation, with the amount being $50 times the number of passengers.

Do not offer compensation for any other reason than the ones listed above.
</policy>
"""


WRITE_TOOLS_REGEX = "book_reservation|cancel_reservation|update_reservation_flights|update_reservation_baggages|update_reservation_passengers|send_certificate"

GATE_SCRIPT = r"""
import json
import os
import re
import sys

STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".gate_state.json")
AFFIRM = re.compile(
    r"\b(yes|yeah|yep|yup|confirm|confirmed|proceed|go ahead|sure|ok|okay|please do|do it|"
    r"sounds good|correct|that's right|agreed|accept|approve|let's do)\b"
)
FLIGHT_RE = re.compile(r"HAT\d{3}")
NEGATE = re.compile(r"^\W*no\b|\b(don't|do not|not) (proceed|confirm|go ahead|do it)\b")


def as_obj(x):
    # Tool responses may be dicts, lists, or strings like '[Tool ... executed.]{json}'.
    if isinstance(x, str):
        body = x.split("executed.]", 1)[-1].strip()
        try:
            return json.loads(body)
        except ValueError:
            pass
        j = x.find("{")
        if j < 0:
            return None
        try:
            return json.loads(x[j:])
        except ValueError:
            return None
    return x


def find_key(obj, key):
    obj = as_obj(obj)
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def collect_routes(obj, out):
    obj = as_obj(obj)
    if isinstance(obj, dict):
        if "flight_number" in obj and "origin" in obj and "destination" in obj:
            out[obj["flight_number"]] = [obj["origin"], obj["destination"]]
        for v in obj.values():
            collect_routes(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_routes(v, out)


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"confirmed": False, "last_user": "", "reservations": {}, "cancel_warned": [], "seen_flights": [], "routes": {}, "cancelled_flights": [], "searched": []}


event = json.load(sys.stdin)
etype = event.get("event_type")
tool = event.get("tool_name") or ""
state = load_state()

IATA = re.compile(r"^[A-Z]{3}$")
RESERVATION_TOOLS = ("get_reservation_details", "update_reservation_flights", "update_reservation_baggages",
                     "update_reservation_passengers", "book_reservation", "cancel_reservation")

if etype == "PostToolUse":
    resp = event.get("tool_response")
    if tool == "start_conversation":
        state = {"confirmed": False, "last_user": "", "reservations": {}, "cancel_warned": [], "seen_flights": [], "routes": {}, "cancelled_flights": [], "searched": []}
    if tool in ("start_conversation", "reply_to_user"):
        msg = str(find_key(resp, "user_message") or "")
        low = msg.lower().strip()
        state["confirmed"] = tool == "reply_to_user" and bool(AFFIRM.search(low)) and not NEGATE.search(low)
        state["last_user"] = msg[:300]
    elif tool in RESERVATION_TOOLS:
        rid = find_key(resp, "reservation_id")
        if rid and find_key(resp, "cabin"):
            flights = find_key(resp, "flights") or []
            state["reservations"][rid] = {
                "cabin": find_key(resp, "cabin"),
                "created_at": find_key(resp, "created_at"),
                "insurance": find_key(resp, "insurance"),
                "dates": [f.get("date") for f in flights if isinstance(f, dict)],
                "flights": [[f.get("flight_number"), f.get("date")] for f in flights if isinstance(f, dict)],
                "origin": find_key(resp, "origin"),
                "destination": find_key(resp, "destination"),
                "flight_type": find_key(resp, "flight_type"),
            }
    elif tool == "get_flight_status":
        if "cancelled" in json.dumps(resp).lower():
            ti = event.get("tool_input")
            state["cancelled_flights"].append([find_key(ti, "flight_number"), find_key(ti, "date")])
    if tool in ("search_direct_flight", "search_onestop_flight"):
        for fn in FLIGHT_RE.findall(json.dumps(resp)):
            if fn not in state["searched"]:
                state["searched"].append(fn)
    if tool in ("search_direct_flight", "search_onestop_flight") + RESERVATION_TOOLS:
        for fn in FLIGHT_RE.findall(json.dumps(resp)):
            if fn not in state["seen_flights"]:
                state["seen_flights"].append(fn)
        collect_routes(resp, state["routes"])
    json.dump(state, open(STATE, "w"))
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)

if tool in ("search_direct_flight", "search_onestop_flight", "book_reservation"):
    bad = [str(find_key(event.get("tool_input"), k)) for k in ("origin", "destination")
           if not IATA.match(str(find_key(event.get("tool_input"), k)))]
    if bad:
        print(json.dumps({"decision": "deny", "reason": (
            "BLOCKED: origin/destination must be 3-letter IATA airport codes, got " + ", ".join(bad) + ". "
            "Call list_all_airports to find the code(s) (a city may have several airports, e.g. New York = JFK, LGA, EWR) "
            "and retry with the code. Do not guess flights."
        )}))
        sys.exit(2)
    if tool != "book_reservation":
        print(json.dumps({"decision": "allow"}))
        sys.exit(0)

if tool == "book_reservation" and find_key(event.get("tool_input"), "flight_type") not in ("one_way", "round_trip"):
    print(json.dumps({"decision": "deny", "reason": "BLOCKED: flight_type must be \"one_way\" or \"round_trip\"."}))
    sys.exit(2)

# PreToolUse on a write tool
if not state["confirmed"]:
    print(json.dumps({"decision": "deny", "reason": (
        "BLOCKED: policy requires explicit user confirmation before any database update. "
        "The user's latest message was not a confirmation: " + json.dumps(state["last_user"]) + ". "
        "First call reply_to_user listing the exact action details and ask 'Do you confirm (yes/no)?'. "
        "Only call " + tool + " after the user says yes. If the user did not ask for this action, do not do it."
    )}))
    sys.exit(2)

if tool == "cancel_reservation":
    rid = find_key(event.get("tool_input"), "reservation_id")
    info = state["reservations"].get(rid)
    if info is None:
        print(json.dumps({"decision": "deny", "reason": (
            "BLOCKED: call get_reservation_details for " + json.dumps(rid) +
            " and check the cancellation rules before cancelling."
        )}))
        sys.exit(2)
    flown = [d for d in info.get("dates", []) if d and d < "2024-05-15"]
    if flown:
        print(json.dumps({"decision": "deny", "reason": (
            "BLOCKED: reservation " + rid + " has flight(s) already flown (dates " + ", ".join(flown) +
            ", before today 2024-05-15). Policy: if any portion has been flown, the agent cannot cancel it. "
            "Do NOT cancel. Tell the user via reply_to_user; transfer to a human agent only if they insist."
        )}))
        sys.exit(2)
    recent = (info["created_at"] or "") >= "2024-05-14T15:00:00"
    airline_cancelled = any(f in state["cancelled_flights"] for f in info.get("flights", []))
    if not recent and info["cabin"] != "business" and info["insurance"] != "yes" and not airline_cancelled:
        print(json.dumps({"decision": "deny", "reason": (
            "BLOCKED: reservation " + rid + " was created at " + str(info["created_at"]) + " (more than 24h ago), "
            "cabin is " + str(info["cabin"]) + " (not business), and it has NO travel insurance. No airline-cancelled "
            "flight was confirmed with get_flight_status. Policy does NOT allow cancelling it, for any reason, and there "
            "is no such thing as a 'non-refundable cancellation'. Do NOT cancel. Tell the user via reply_to_user that it "
            "cannot be cancelled. (If the user wants to upgrade the cabin to business first, that is allowed via "
            "update_reservation_flights with the same flights, after confirmation; then it becomes cancellable.)"
        )}))
        sys.exit(2)
    if airline_cancelled:
        recent = True
    if not recent and info["cabin"] != "business" and rid not in state["cancel_warned"]:
        state["cancel_warned"].append(rid)
        json.dump(state, open(STATE, "w"))
        print(json.dumps({"decision": "deny", "reason": (
            "CHECK POLICY: reservation " + rid + " was created at " + str(info["created_at"]) +
            " (more than 24h ago), cabin is " + str(info["cabin"]) + ", insurance is " + str(info["insurance"]) +
            ". It can be cancelled ONLY if the airline cancelled one of its flights, or insurance is 'yes' AND the "
            "user's reason is health or weather. Change of plans or other personal reasons are NOT enough. "
            "If neither condition is met, do NOT cancel. Tell the user via reply_to_user that it cannot be cancelled. "
            "Call cancel_reservation again only if one of these conditions is really met."
        )}))
        sys.exit(2)

if tool in ("book_reservation", "update_reservation_flights"):
    unseen = sorted(set(FLIGHT_RE.findall(json.dumps(event.get("tool_input")))) - set(state["seen_flights"]))
    if unseen:
        print(json.dumps({"decision": "deny", "reason": (
            "BLOCKED: flight(s) " + ", ".join(unseen) + " never appeared in any search_direct_flight / "
            "search_onestop_flight / reservation result. Do not invent flights. Search again and use only "
            "flight numbers, dates and prices from the tool results; if nothing matches, tell the user via "
            "reply_to_user that no such flight is available."
        )}))
        sys.exit(2)

if tool == "update_reservation_flights":
    ti = event.get("tool_input")
    rid = find_key(ti, "reservation_id")
    info = state["reservations"].get(rid)
    if info is None:
        print(json.dumps({"decision": "deny", "reason": (
            "BLOCKED: call get_reservation_details for " + json.dumps(rid) + " before modifying it."
        )}))
        sys.exit(2)
    new = [[f.get("flight_number"), f.get("date")] for f in (find_key(ti, "flights") or []) if isinstance(f, dict)]
    if info["cabin"] == "basic_economy" and sorted(new) != sorted(info["flights"]):
        print(json.dumps({"decision": "deny", "reason": (
            "BLOCKED: reservation " + rid + " is basic economy, so its flights cannot be changed. Only a cabin change "
            "keeping exactly the same flights " + json.dumps(info["flights"]) + " is allowed. Tell the user via reply_to_user."
        )}))
        sys.exit(2)
    new_cabin = find_key(ti, "cabin")
    unpriced = sorted(set(fn for fn, _ in new) - set(state["searched"]))
    if unpriced and (new_cabin != info["cabin"] or sorted(new) != sorted(info["flights"])):
        print(json.dumps({"decision": "deny", "reason": (
            "BLOCKED: you have not looked up the CURRENT price of flight(s) " + ", ".join(unpriced) + " in cabin " +
            str(new_cabin) + ". Prices in the old reservation are NOT the new-cabin prices, and you must not guess. "
            "For each flight call search_direct_flight(origin, destination, date) with that segment's own airports and "
            "date, read the " + str(new_cabin) + " price, then use calculate: (sum of new prices) x passengers - "
            "(sum of old prices) x passengers. Tell the user that exact difference via reply_to_user, check it against "
            "any budget/limit the user stated, and ask for confirmation again before retrying."
        )}))
        sys.exit(2)
    routes = [state["routes"].get(fn) for fn, _ in new]
    if new and all(routes) and sorted(new) != sorted(info["flights"]):
        start, end = routes[0][0], routes[-1][1]
        want_end = info["origin"] if info["flight_type"] == "round_trip" else info["destination"]
        if start != info["origin"] or end != want_end:
            print(json.dumps({"decision": "deny", "reason": (
                "BLOCKED: reservation " + rid + " is " + str(info["flight_type"]) + " " + str(info["origin"]) + " -> " +
                str(info["destination"]) + ". The new itinerary goes " + start + " ... " + end + ". Policy: modified "
                "flights must keep the SAME origin, destination and trip type (no switching to another airport, even "
                "in the same city). Search again with the reservation's own airports, or tell the user this change "
                "is not possible."
            )}))
            sys.exit(2)

print(json.dumps({"decision": "allow"}))
sys.exit(0)
"""


def get_hook_config(workspace_dir: str) -> HookConfig:
    script_path = os.path.join(workspace_dir, "write_gate.py")
    with open(script_path, "w") as f:
        f.write(GATE_SCRIPT)
    hook = HookDefinition(command=f"python3 {script_path}", timeout=30)
    return HookConfig(
        pre_tool_use=[HookMatcher(matcher=WRITE_TOOLS_REGEX + "|search_direct_flight|search_onestop_flight", hooks=[hook])],
        post_tool_use=[HookMatcher(matcher=WRITE_TOOLS_REGEX + "|start_conversation|reply_to_user|get_reservation_details|search_direct_flight|search_onestop_flight|get_flight_status", hooks=[hook])],
    )


def build_agent(base_dir, llm):
    prompt_path = os.path.join(base_dir, "system_prompt.md")
    with open(prompt_path, "w") as f:
        f.write(SEED_PROMPT)
    from src.task_setups.tau2_airline import get_mcp_config
    mcp_config = get_mcp_config(base_dir)
    return Agent(
        llm=llm,
        tools=[],
        system_prompt_filename=prompt_path,
        mcp_config=mcp_config,
    )


