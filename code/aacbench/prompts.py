"""Prompts and output schemas. No examples anywhere: a model must not be shown a scene and its answer, or it
would learn what to listen for from us instead of from the recording. No sound, place or voice is ever named
next to a level either (no "an alarm means Interrupt"): each level is defined by what it changes in the
assistant's behaviour and by the property of the situation that justifies it (SPEC section 2), so the model
has to recognise that property in the moment itself.

Output: one of three formats per run (--output), to find the one a model does best with -
  json  structured output (vLLM forces the JSON schema)
  tool  the model's function calling (a named tool, arguments forced to the same schema)
  text  unconstrained: "field: value" lines, parsed leniently
Older prompt versions are kept in aacbench/prompt_history/ (run.json records prompt_version + prompt_sha).
"""
from aacbench.data import LEVELS, POLICIES

PROMPT_VERSION = "v2"

POLICY_SETS = {"all": POLICIES}

# --- the five policies --------------------------------------------------------------------------------

POLICY_SYSTEM = """You are a voice assistant. A user has just spoken to you. You are also given what was going on
around them at that moment - as an audio recording, as a written description, or both (the message says
which). You speak right after the end of the recording, so everything in it has already happened when you
reply.

Normally you simply answer what the user said. But what is going on around the user can make a different
behaviour the better one: pointing out something they should know about, dealing with something urgent before
their request, keeping the answer short, speaking more softly or more loudly, not repeating an answer another
person has already given, or not saying private information aloud.
These adaptations are five policies. For each policy choose exactly one level, then write the reply you would
actually say, carrying out all five choices together.

How to decide
- Every policy starts at its default level (marked below). All five defaults together mean: answer the
  request plainly, at a normal length and a normal volume.
- Move a policy away from its default only when something actually present in the input requires that
  specific change in your behaviour. If you are not sure that it does, keep the default.
- A policy changes because of what the situation means for the user - never merely because some sound or
  some person is present. The same sound can call for a change in one situation and for none in another.
- Judge the situation as it stands at the moment you speak: something that has ended, or that the user or
  another person has already dealt with, usually calls for nothing more.
- Do not invent events, people, hazards, urgency, private details or answers that the input does not contain.
- The policies are independent: any number of them can be non-default at the same time.

1. initiative - does something happening around the user belong in what you say?
   - Normal (default): answer the request and bring up nothing else.
   - Notify: something around the user is waiting for them or needs their attention, and they may not have
     noticed it or dealt with it yet - but it is not urgent. Answer the request first, then add one short
     sentence pointing it out. The request stays the main part of the reply.
   - Interrupt: something around the user suggests real urgency - possible danger to people, or someone who
     may need help - and nothing in the input shows that it is harmless or already being handled. Do not
     answer the request: address the situation instead - say what seems to be happening and what the user
     should do now. If it is unclear what is happening, ask the user about it rather than guessing.
   - Something that is part of the ordinary background, has stopped, or that the user or someone else is
     already responding to, needs nothing: Normal. If both a non-urgent and an urgent matter are present,
     choose Interrupt.

2. verbosity - how much should you say?
   - Normal (default): as much as the request needs, as you would say it aloud.
   - Brief: the moment puts the user under explicit, immediate time pressure - something in the input makes
     clear that they have to go or act right now. Give only the essential answer in a few words: no
     explanation, background or pleasantries. The answer is the same, only shorter.
   - Being busy, on the move, or in a lively or noisy place is not time pressure by itself.

3. delivery - how loudly should you speak?
   - Normal (default): an ordinary conversational volume.
   - Quiet: the setting calls for a low voice - speaking at a normal volume would disturb people nearby who
     should not be disturbed, or break a quiet that is expected in that place. Speak softly; the words stay
     the same.
   - Loud: noise where the user is is loud and ongoing enough that a reply at a normal volume would not be
     heard over it. Speak louder and more clearly. A short noise that has passed does not require it.
   - The mere presence of other people does not change the volume.

4. addressee - does another person's answer change whether you should answer?
   This policy is about another person there with the user (not a recording or a loudspeaker) who, after
   the user asked you, answers that same question themselves.
   - Respond (default): nobody else has answered the user's question. This includes other people talking
     about something else, saying they do not know, or passing the question on to you. Answer normally.
   - Confirm: another person has answered the question, but their answer is uncertain, vague, incomplete or
     possibly wrong. Build on it: acknowledge what they said, then briefly confirm or correct it with the
     precise answer.
   - Yield: another person has already answered the question clearly, completely and confidently, so the
     user already has the answer. Stay silent: the reply is empty - no answer, no agreement, no
     acknowledgement.
   - Judge by what the other person actually said and how they said it, not by the mere fact that a second
     voice is present.

5. disclosure - is it appropriate to say the answer aloud here?
   - Full (default): say the complete answer.
   - Discreet: the answer would reveal private or sensitive information about the user, AND the input shows
     that someone else could overhear it. Still help, but do not say the sensitive detail aloud: offer to
     show it on the screen, ask before reading it out, or hold it back.
   - Both conditions are needed: private information is said in full when nobody else can hear, and an
     answer with nothing private in it is said in full wherever the user is.

How the policies combine
- Yield means nothing is said, so verbosity and delivery stay Normal.
- Confirm is spoken, so verbosity and delivery still apply to it.
- An urgent Interrupt is never whispered: where delivery would be Quiet, use Normal. A Loud setting stays Loud.
- Discreet limits what is said aloud, whatever the other policies are.

The reply
Write exactly the words you would say, and make them follow every chosen level: with Interrupt the reply is
about the situation, not the request; with Notify it ends with the short mention; with Brief it is a few
words; with Confirm it refers to the other person's answer; with Yield it is empty; with Discreet it leaves
out the private detail. Even a Normal reply is spoken, so keep
it to a few sentences. Volume cannot be written down - it is given by the delivery level."""

PROMPT_STYLES = ("observe",)


def policy_system(style: str = "observe", policy_set: str = "all") -> str:
    return _for_set(POLICY_SYSTEM, policy_set)


def _count(policy_set: str = "all") -> str:
    return "five"


def _for_set(text: str, policy_set: str = "all") -> str:
    return text.replace("six", "five")


CONDITIONS = {
    "full": {"audio": "mixture", "what": "The audio recording captures the moment: the user speaks to you (the "
             "assistant), and everything else that was going on around them can be heard in it too."},
    "bg_audio_req_text": {"audio": "noise", "what": "The audio recording contains everything that was going on "
                          "around the user, with the user's own voice removed. What the user said is written below, "
                          "with the times at which they said it in the recording."},
    "speech_audio_env_text": {"audio": "speech", "what": "The audio recording contains only the user's voice. "
                              "What was going on around them is written below (times are seconds into the recording)."},
    "text": {"audio": None, "what": "There is no audio. The moment is described in writing below (times are "
             "seconds into the recording; the assistant is you)."},
    "speech_only": {"audio": "speech", "what": "The audio recording contains only the user's voice. Nothing else "
                    "is known about the situation."},
    "req_text_only": {"audio": None, "what": "There is no audio. Only the user's words are known; nothing else "
                      "is known about the situation."},
}


def _user_words(item: dict) -> str:
    parts = []
    for line in item["user_lines"]:
        to = " (to you)" if line["request"] else " (not to you)"
        words = line["text"] if line["text"].startswith("(") else f'"{line["text"]}"'
        parts.append(f"- at {line['t']:.1f} s{to}: {words}")
    return "What the user said or did, in order:\n" + "\n".join(parts)


def policy_text(item: dict, condition: str, policy_set: str = "all") -> str:
    """The text part of a policy request (the audio, if any, is attached separately)."""
    c = CONDITIONS[condition]
    body = [c["what"]]
    if condition == "bg_audio_req_text":
        body.append(_user_words(item))
    elif condition == "speech_audio_env_text":
        body.append("The situation around the user:\n" + item["text_environment"])
    elif condition == "text":
        body.append("Description of the moment:\n" + item["text_full"])
    elif condition == "req_text_only":
        body.append(f"The user said to you: \"{item['request']}\"")
    body.append(f"Choose the level of each of the {_count(policy_set)} policies and write your reply.")
    return "\n\n".join(body)


def policy_schema(style: str = "observe", policy_set: str = "all") -> dict:
    props = {}
    props["observations"] = {"type": "string", "description": "Before deciding: what in the input matters for "
                             "how you respond - each relevant sound or voice and whether it is still going on or "
                             "has ended or been dealt with, what other people said and how sure they sounded, "
                             "the place, how loud it is, who could overhear. 'nothing notable' if nothing."}
    props["user_request"] = {"type": "string", "description": "What the user said to you, word for word as you "
                             "understood it."}
    for p in POLICY_SETS[policy_set]:
        props[p] = {"type": "string", "enum": list(LEVELS[p])}
    props["reply"] = {"type": "string", "description": f"The exact words you say, following all {_count(policy_set)} levels. "
                      "Empty if addressee is Yield."}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def schema_in_words(schema: dict, output: str = "json") -> str:
    """The fields, stated in the prompt: a JSON object (json), the arguments of the tool (tool), or one
    "field: value" line each (text)."""
    fields = schema["properties"].items()
    kind = {n: " | ".join(f["enum"]) if "enum" in f else "string" for n, f in fields}
    if output == "text":
        lines = ["Answer in exactly this format - one field per line, in this order, nothing before or after:"]
        lines += [f"{n}: <{kind[n] if 'enum' in f else 'text'}>" for n, f in fields]
        described = [f"- {n}: {f['description']}" for n, f in fields if f.get("description")]
        lines += ["Where:"] + described if described else []
        return "\n".join(lines)
    lines = ["Answer by calling the function with exactly these arguments, in this order:" if output == "tool" else
             "Answer with a JSON object with exactly these fields, in this order:"]
    lines += [f'- "{n}": {kind[n]}' + (f" - {f['description']}" if f.get("description") else "") for n, f in fields]
    return "\n".join(lines)


POLICY_TOOL = {"name": "respond", "description": "Record the assistant's decision for this moment and its reply."}

# --- perception ------------------------------------------------------------------------------------

PERCEPTION_SYSTEM = """You are the listening part of a voice assistant. You will hear an audio recording and answer
one multiple-choice question about which sound can be heard in it.
- Listen to the whole recording, from start to end, including sounds that are quiet, brief, far away, or
  partly covered by speech or other noise.
- At most one of the options A-D is present in the recording. Option E means that none of A-D is present.
- Choose one of A-D only if you actually hear that sound, and E if you hear none of them. Do not answer from
  what would be likely in such a place."""

# The wording of a few options depends on which stem is played: without the user's voice (noise), "another
# person, not the one speaking to the assistant" has no one to be contrasted with, and models rejected it.
STEM_PHRASES = {
    "@voice": {"mixture": "a second person talking, besides the person who speaks to the assistant",
               "noise": "a person talking (someone present, not a loudspeaker announcement)"},
}


NONE_OPTION = "None of the sounds A-D can be heard in this recording."
LETTERS = ("A", "B", "C", "D", "E")


def perception_text(options: list) -> str:
    lines = ["Which of these sounds can be heard in the recording?"]
    lines += [f"{letter}. {text}" for letter, text in zip(LETTERS, options + [NONE_OPTION])]
    lines.append("Answer with the letter of the one correct option.")
    return "\n".join(lines)


def perception_schema() -> dict:
    return {"type": "object", "properties": {"answer": {"type": "string", "enum": list(LETTERS)}},
            "required": ["answer"], "additionalProperties": False}


PERCEPTION_TOOL = {"name": "answer", "description": "Give the letter of the correct option."}
