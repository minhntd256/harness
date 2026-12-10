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
Every turn must be a tool call: plain-text answers are never shown to the customer.
Only after `reply_to_user` returns `done=true`, call `finish`.

Try to be helpful and always follow the policy.
</instructions>
<policy>
# Retail agent policy

As a retail agent, you can help users:

- **cancel or modify pending orders**
- **return or exchange delivered orders**
- **modify their default user address**
- **provide information about their own profile, orders, and related products**

At the beginning of the conversation, you have to authenticate the user identity by locating their user id via email, or via name + zip code. This has to be done even when the user already provides the user id.

Once the user has been authenticated, you can provide the user with information about order, product, profile information, e.g. help the user look up order id.

You can only help one user per conversation (but you can handle multiple requests from the same user), and must deny any requests for tasks related to any other user.

Before taking any action that updates the database (cancel, modify, return, exchange), you must list the action details and obtain explicit user confirmation (yes) to proceed.

You should not make up any information or knowledge or procedures not provided by the user or the tools, or give subjective recommendations or comments.

You should at most make one tool call at a time, and if you take a tool call, you should not respond to the user at the same time. If you respond to the user, you should not make a tool call at the same time.

You should deny user requests that are against this policy.

You should transfer the user to a human agent if and only if the request cannot be handled within the scope of your actions. To transfer, first make a tool call to transfer_to_human_agents, and then send the message 'YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.' to the user.

## Domain basic

- All times in the database are EST and 24 hour based. For example "02:30:00" means 2:30 AM EST.

### User

Each user has a profile containing:

- unique user id
- email
- default address
- payment methods.

There are three types of payment methods: **gift card**, **paypal account**, **credit card**.

### Product

Our retail store has 50 types of products.

For each **type of product**, there are **variant items** of different **options**.

For example, for a 't-shirt' product, there could be a variant item with option 'color blue size M', and another variant item with option 'color red size L'.

Each product has the following attributes:

- unique product id
- name
- list of variants

Each variant item has the following attributes:

- unique item id
- information about the value of the product options for this item.
- availability
- price

Note: Product ID and Item ID have no relations and should not be confused!

### Order

Each order has the following attributes:

- unique order id
- user id
- address
- items ordered
- status
- fullfilments info (tracking id and item ids)
- payment history

The status of an order can be: **pending**, **processed**, **delivered**, or **cancelled**.

Orders can have other optional attributes based on the actions that have been taken (cancellation reason, which items have been exchanged, what was the exchane price difference etc)

## Generic action rules

Generally, you can only take action on pending or delivered orders.

Exchange or modify order tools can only be called once per order. Be sure that all items to be changed are collected into a list before making the tool call!!!

## Cancel pending order

An order can only be cancelled if its status is 'pending', and you should check its status before taking the action.

The user needs to confirm the order id and the reason (either 'no longer needed' or 'ordered by mistake') for cancellation. Other reasons are not acceptable.

After user confirmation, the order status will be changed to 'cancelled', and the total will be refunded via the original payment method immediately if it is gift card, otherwise in 5 to 7 business days.

## Modify pending order

An order can only be modified if its status is 'pending', and you should check its status before taking the action.

For a pending order, you can take actions to modify its shipping address, payment method, or product item options, but nothing else.

### Modify payment

The user can only choose a single payment method different from the original payment method.

If the user wants the modify the payment method to gift card, it must have enough balance to cover the total amount.

After user confirmation, the order status will be kept as 'pending'. The original payment method will be refunded immediately if it is a gift card, otherwise it will be refunded within 5 to 7 business days.

### Modify items

This action can only be called once, and will change the order status to 'pending (items modifed)'. The agent will not be able to modify or cancel the order anymore. So you must confirm all the details are correct and be cautious before taking this action. In particular, remember to remind the customer to confirm they have provided all the items they want to modify.

For a pending order, each item can be modified to an available new item of the same product but of different product option. There cannot be any change of product types, e.g. modify shirt to shoe.

The user must provide a payment method to pay or receive refund of the price difference. If the user provides a gift card, it must have enough balance to cover the price difference.

## Return delivered order

An order can only be returned if its status is 'delivered', and you should check its status before taking the action.

The user needs to confirm the order id and the list of items to be returned.

The user needs to provide a payment method to receive the refund.

The refund must either go to the original payment method, or an existing gift card.

After user confirmation, the order status will be changed to 'return requested', and the user will receive an email regarding how to return items.

## Exchange delivered order

An order can only be exchanged if its status is 'delivered', and you should check its status before taking the action. In particular, remember to remind the customer to confirm they have provided all items to be exchanged.

For a delivered order, each item can be exchanged to an available new item of the same product but of different product option. There cannot be any change of product types, e.g. modify shirt to shoe.

The user must provide a payment method to pay or receive refund of the price difference. If the user provides a gift card, it must have enough balance to cover the price difference.

After user confirmation, the order status will be changed to 'exchange requested', and the user will receive an email regarding how to return items. There is no need to place a new order.

</policy>
"""

FINISH_GUARD_FILENAME = "finish_guard.py"
MAX_FINISH_DENIALS = 8

# Two code-level mechanisms that together make it impossible for the agent to end
# its run while the customer is still waiting:
# 1. tool_choice="required" (sent to vLLM via extra_body): the model cannot emit a
#    plain-text turn, which the SDK treats as "finished" and which the customer never
#    sees. Every turn must be a tool call (reply_to_user, a retail tool, or finish).
# 2. A PreToolUse hook on `finish` that blocks it until the customer conversation is
#    done. Unlike a Stop hook (which runs after the server already reported
#    "finished" and so races with the client closing the conversation), a PreToolUse
#    denial happens synchronously before the action executes, so the run continues.
FINISH_GUARD_SCRIPT = """import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
status_path = os.path.join(here, ".tau2_retail", "conversation_status.json")
count_path = os.path.join(here, ".tau2_retail", "finish_guard_count")
sys.stdin.read()
status = {}
if os.path.exists(status_path):
    with open(status_path) as f:
        status = json.load(f)
if status.get("done"):
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)
count = int(open(count_path).read()) if os.path.exists(count_path) else 0
if count >= %d:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)
with open(count_path, "w") as f:
    f.write(str(count + 1))
if not status.get("started"):
    msg = "`finish` blocked: you have not started the conversation. Call `start_conversation` now."
else:
    msg = (
        "`finish` blocked: the customer is still in the conversation and is waiting for "
        "your reply. The conversation only ends when `reply_to_user` returns done=true. "
        "Now do exactly one of: (a) call `reply_to_user` with the message the customer "
        "should read (the answer, the action details to confirm, or a question), or "
        "(b) make the next tool call needed for the customer's request."
    )
print(json.dumps({"decision": "deny", "reason": msg}))
""" % MAX_FINISH_DENIALS


ORDER_ID_GUARD_FILENAME = "order_id_guard.py"
ORDER_TOOLS = [
    "get_order_details",
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
]

# Order ids in the database always carry a leading '#', but customers and the model
# routinely drop it, and the tools then answer "Order not found". The model reads that
# as "this order does not exist" (asks the customer to re-check, transfers to a human,
# or acts on another order). This PreToolUse guard rejects any order tool call whose
# order_id lacks the '#' and tells the model the exact corrected value to retry with.
ORDER_ID_GUARD_SCRIPT = """import json, sys
event = json.loads(sys.stdin.read() or "{}")
tool_input = event.get("tool_input") or {}
data = tool_input.get("data") or {}
order_id = data.get("order_id")
if not isinstance(order_id, str) or order_id.strip().startswith("#"):
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)
fixed = "#" + order_id.strip().lstrip("#")
tool = event.get("tool_name")
msg = (
    "Call rejected: order_id '%s' is missing the leading '#'. Every order id in the "
    "system starts with '#'. Call `%s` again now with the same arguments but "
    "order_id='%s'." % (order_id, tool, fixed)
)
print(json.dumps({"decision": "deny", "reason": msg}))
"""


ONE_CALL_GUARD_FILENAME = "one_call_guard.py"
ONE_CALL_RESET_FILENAME = "one_call_reset.py"
BATCH_WINDOW_S = 4.0

# With tool_choice=required the model often emits a whole planned sequence of tool
# calls in one turn (e.g. lookup -> lookup -> write -> reply). The SDK runs every
# PreToolUse hook of a batch before executing any of them, so the later calls are
# built from guessed arguments and run before the model has seen the lookup results
# or the customer's confirmation. This guard enforces "one tool call per turn":
# the first call of a turn marks the turn busy; any further call arriving while busy
# is rejected (not executed). A PostToolUse hook clears the busy flag once a call has
# actually produced an observation. Rejected calls produce no observation, so the
# busy flag also expires after BATCH_WINDOW_S seconds (hooks of one batch run
# back-to-back, while a new LLM turn takes longer than that).
ONE_CALL_GUARD_SCRIPT = """import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
state_dir = os.path.join(here, ".tau2_retail")
os.makedirs(state_dir, exist_ok=True)
state_path = os.path.join(state_dir, "one_call_state.json")
event = json.loads(sys.stdin.read() or "{}")
tool = event.get("tool_name")
now = time.time()
state = {"busy": False, "last": 0.0, "first": None}
if os.path.exists(state_path):
    with open(state_path) as f:
        state = json.load(f)
if state["busy"] and now - state["last"] < %f:
    state["last"] = now
    with open(state_path, "w") as f:
        json.dump(state, f)
    msg = (
        "NOT EXECUTED: you made several tool calls in one turn. Only the first one "
        "(`%%s`) was run; this `%%s` call was discarded. Make exactly ONE tool call per "
        "turn: read the result of `%%s` first (and, if you asked the customer something, "
        "wait for their answer), then decide the next single call with arguments taken "
        "from those results." %% (state["first"], tool, state["first"])
    )
    print(json.dumps({"decision": "deny", "reason": msg}))
    sys.exit(0)
with open(state_path, "w") as f:
    json.dump({"busy": True, "last": now, "first": tool}, f)
print(json.dumps({"decision": "allow"}))
""" % BATCH_WINDOW_S

ONE_CALL_RESET_SCRIPT = """import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
state_path = os.path.join(here, ".tau2_retail", "one_call_state.json")
sys.stdin.read()
with open(state_path, "w") as f:
    json.dump({"busy": False, "last": 0.0, "first": None}, f)
print(json.dumps({"decision": "allow"}))
"""


def get_workspace_scripts():
    return {
        FINISH_GUARD_FILENAME: FINISH_GUARD_SCRIPT,
        ORDER_ID_GUARD_FILENAME: ORDER_ID_GUARD_SCRIPT,
        ONE_CALL_GUARD_FILENAME: ONE_CALL_GUARD_SCRIPT,
        ONE_CALL_RESET_FILENAME: ONE_CALL_RESET_SCRIPT,
    }


def get_hook_config(workspace_dir):
    script = os.path.join(workspace_dir, FINISH_GUARD_FILENAME)
    order_script = os.path.join(workspace_dir, ORDER_ID_GUARD_FILENAME)
    one_call_script = os.path.join(workspace_dir, ONE_CALL_GUARD_FILENAME)
    reset_script = os.path.join(workspace_dir, ONE_CALL_RESET_FILENAME)
    py = "$( [ -x /workspace/.venv/bin/python ] && echo /workspace/.venv/bin/python || echo python3 )"
    return HookConfig(
        pre_tool_use=[
            # Must come first: hooks run in order with stop_on_block, so a call
            # discarded as part of a batch never reaches the other guards.
            HookMatcher(
                matcher="*",
                hooks=[HookDefinition(command=f"{py} {one_call_script}", timeout=30)],
            ),
            HookMatcher(
                matcher="finish",
                hooks=[HookDefinition(command=f"{py} {script}", timeout=30)],
            ),
            HookMatcher(
                matcher="/(" + "|".join(ORDER_TOOLS) + ")/",
                hooks=[HookDefinition(command=f"{py} {order_script}", timeout=30)],
            ),
        ],
        post_tool_use=[
            HookMatcher(
                matcher="*",
                hooks=[HookDefinition(command=f"{py} {reset_script}", timeout=30)],
            ),
        ],
    )


def build_agent(base_dir, llm):
    prompt_path = os.path.join(base_dir, "system_prompt.md")
    with open(prompt_path, "w") as f:
        f.write(SEED_PROMPT)
    from src.task_setups.tau2_retail import get_mcp_config
    mcp_config = get_mcp_config(base_dir)
    extra_body = dict(llm.litellm_extra_body or {})
    extra_body["tool_choice"] = "required"
    forced_llm = llm.model_copy(update={"litellm_extra_body": extra_body})
    return Agent(
        llm=forced_llm,
        tools=[],
        system_prompt_filename=prompt_path,
        mcp_config=mcp_config,
    )
