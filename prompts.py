BANKING77 = [
    "activate my card", "age limit", "apple pay or google pay", "atm support", "automatic top up",
    "balance not updated after bank transfer", "balance not updated after cheque or cash deposit",
    "beneficiary not allowed", "cancel transfer", "card about to expire", "card acceptance", "card arrival",
    "card delivery estimate", "card linking", "card not working", "card payment fee charged",
    "card payment not recognised", "card payment wrong exchange rate", "card swallowed", "cash withdrawal charge",
    "cash withdrawal not recognised", "change pin", "compromised card", "contactless not working", "country support",
    "declined card payment", "declined cash withdrawal", "declined transfer", "direct debit payment not recognised",
    "disposable card limits", "edit personal details", "exchange charge", "exchange rate", "exchange via app",
    "extra charge on statement", "failed transfer", "fiat currency support", "get disposable virtual card",
    "get physical card", "getting spare card", "getting virtual card", "lost or stolen card", "lost or stolen phone",
    "order physical card", "passcode forgotten", "pending card payment", "pending cash withdrawal", "pending top up",
    "pending transfer", "pin blocked", "receiving money", "refund not showing up", "request refund",
    "reverted card payment", "supported cards and currencies", "terminate account", "top up by bank transfer charge",
    "top up by card charge", "top up by cash or cheque", "top up failed", "top up limits", "top up reverted",
    "topping up by card", "transaction charged twice", "transfer fee charged", "transfer into account",
    "transfer not received by recipient", "transfer timing", "unable to verify identity", "verify my identity",
    "verify source of funds", "verify top up", "virtual card not working", "visa or mastercard",
    "why verify identity", "wrong amount of cash received", "wrong exchange rate for cash withdrawal",
]

CLINC150 = [
    "restaurant reviews", "nutrition info", "account blocked", "oil change how", "time", "weather", "redeem rewards",
    "interest rate", "gas type", "accept reservations", "smart home", "user name", "report lost card", "repeat",
    "whisper mode", "what are your hobbies", "order", "jump start", "schedule meeting", "meeting schedule",
    "freeze account", "what song", "meaning of life", "restaurant reservation", "traffic", "make call", "text",
    "bill balance", "improve credit score", "change language", "no", "measurement conversion", "timer", "flip coin",
    "do you have pets", "balance", "tell joke", "last maintenance", "exchange rate", "uber", "car rental",
    "credit limit", "shopping list", "expiration date", "routing", "meal suggestion", "tire change", "todo list",
    "card declined", "rewards balance", "change accent", "vaccines", "reminder update", "food last", "change ai name",
    "bill due", "who do you work for", "share location", "international visa", "calendar", "translate", "carry on",
    "book flight", "insurance change", "todo list update", "timezone", "cancel reservation", "transactions",
    "credit score", "report fraud", "spending history", "directions", "spelling", "insurance", "what is your name",
    "reminder", "where are you from", "distance", "payday", "flight status", "find phone", "greeting", "alarm",
    "order status", "confirm reservation", "cook time", "damaged card", "reset settings", "pin change",
    "replacement card duration", "new card", "roll dice", "income", "taxes", "date", "who made you", "pto request",
    "tire pressure", "how old are you", "rollover 401k", "pto request status", "how busy", "application status",
    "recipe", "calendar update", "play music", "yes", "direct deposit", "credit limit change", "gas", "pay bill",
    "ingredients list", "lost luggage", "goodbye", "what can i ask you", "book hotel", "are you a bot", "next song",
    "change speed", "plug type", "maybe", "w2", "oil change when", "thank you", "shopping list update", "pto balance",
    "order checks", "travel alert", "fun fact", "sync device", "schedule maintenance", "apr", "transfer",
    "ingredient substitution", "calories", "current location", "international fees", "calculator", "definition",
    "next holiday", "update playlist", "mpg", "min payment", "change user name", "restaurant suggestion",
    "travel notification", "cancel", "pto used", "travel suggestion", "change volume",
]


def classify(labels):
    return (
        "You are an useful assistant.\n"
        "Your task is to classify user queries into one of the following types: " + ", ".join(labels) + ".\n"
        "\n"
        "Provide your prediction only, without any explanation."
    )


SYSTEM = {
    "banking77": classify(BANKING77),
    "clinc150": classify(CLINC150),
    "gsm": (
        'As an expert problem solver, solve step by step the following mathematical questions. Your total response '
        'should be no more than 768 words. You MUST end your response with a new line where your final answer is '
        'presented in the form "#### {}". For example:\n'
        '{your step by step solution}\n'
        '#### 42'
    ),
    "minicheck": (
        'You are a helpful assistant that may think briefly before giving your final answer but your overall '
        'response must be within 768 words.'
    ),
    "tablebench": (
        'You are a helpful assistant. You will provide an explanation before your answer but your total response '
        'should be no more than 768 words.'
    ),
    "chemistry": (
        'As an expert in chemistry, solve step by step the following question. Your total response should be no '
        'more than 768 words. You MUST end your response with a new line where your final answer is presented in '
        'the form "Final Answer: {}". For example:\n'
        '{your step by step solution}\n'
        'Final Answer: A'
    ),
}

MINICHECK_USER = (
    'Determine whether the provided claim is consistent with the corresponding document. Consistency in this '
    'context implies that all information presented in the claim is substantiated by the document. If not, it '
    'should be considered inconsistent.\n'
    'Document: [DOCUMENT]\n'
    '\n'
    'Claim: [CLAIM]\n'
    '\n'
    'Please assess the claim’s consistency with the document. Give your final answer on a new line with either '
    '"yes" or "no" like this:\n'
    'Final Answer: {yes or no}'
)

# teacher prompts for distillation
TEACHER = {
    "text": (
        '\n'
        '$orig_content\n'
        '\n'
        'The following is an example response to the question produced by a strong API model (Gemini). It does not '
        'contain the actual thinking trace of Gemini but provides a summary of its thinking, marked by the '
        '<thought></thought> tokens. This Gemini response may or may not be consistent with the length requirement '
        'you need to follow. You can learn from it but should produce your own response.\n'
        '$output_text\n'
        '\n'
        'Now answer with a response of your own, including the thinking process.\n'
    ),
    "label": (
        '\n'
        '$orig_content\n'
        '\n'
        'The following is an example response to the query produced by a strong API model (Gemini). You should '
        'extract the final classification label from the response.\n'
        '$output_text\n'
        '\n'
        'Now answer with the final classification label.\n'
    ),
}
