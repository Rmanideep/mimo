"""Person profiles keep one grounded line for a story, not a stack of labels."""

from app.services.profile_canon import (
    family_lines,
    fully_supported,
    is_circular,
    proposed_profile_facts,
    relation_is_grounded,
    self_portrait_lines,
    sentences_about,
    span_about,
)

LONG_NOTE = (
    "it's been so many days since I talked to my friend Hemanth, he's also a pilot, "
    "he's an Air Force officer, he flies Jaguar, he's kind of cool, he's funny, witty too, "
    "he has a girlfriend too, who is based in Delhi, and Jathin also dated some girl, "
    "he did a Air Hostess, but they had a breakup, and Chanikya is going to SSB, "
    "this will be his 4th attempt"
)


def test_a_breakup_stays_on_jathin_and_does_not_repeat_his_name():
    span = span_about("Jathin", LONG_NOTE, ["Hemanth", "Jathin", "Chanikya"])
    facts = proposed_profile_facts("Jathin", span)
    assert ("relationship_note", "Dated an air hostess. They had a breakup.") in facts
    assert all("delhi" not in value.lower() for _pred, value in facts)
    assert is_circular("Jathin", "broken up with Jathin")
    assert fully_supported("Dated an air hostess. They had a breakup.", span)


def test_hemanth_keeps_the_delhi_girlfriend_as_one_line():
    span = span_about("Hemanth", LONG_NOTE, ["Hemanth", "Jathin", "Chanikya"])
    facts = proposed_profile_facts("Hemanth", span)
    assert ("relationship_note", "Has a girlfriend based in Delhi.") in facts
    assert ("has_trait", "witty") in facts
    assert ("has_trait", "funny") in facts
    assert all(predicate != "preparing_for" for predicate, _value in facts)


def test_best_friend_does_not_spill_onto_the_next_person():
    note = "My best friend is Jathin. Hemanth is my friend and a pilot."
    names = ["Jathin", "Hemanth"]
    assert "best friend" in sentences_about("Jathin", [note], names).lower()
    assert "best friend" not in sentences_about("Hemanth", [note], names).lower()
    assert "friend" in sentences_about("Hemanth", [note], names).lower()
    grandma = "My grandma is staying at our home. Her name is Sanyasamma. She is short."
    assert "grandma" in sentences_about("Sanyasamma", [grandma], ["Sanyasamma"]).lower()


def test_a_role_is_kept_only_when_the_note_says_it():
    assert relation_is_grounded("friend", LONG_NOTE)
    assert relation_is_grounded("best_friend", "My best friend name is Jathin")
    assert not relation_is_grounded("friend", "Jagadesh hasn't called me for days.")
    assert not relation_is_grounded("acquaintance", "Chanikya is going to SSB")
    assert relation_is_grounded("grandmother", "My grandma is staying at our home")


def test_your_profile_keeps_family_and_the_lasting_lines():
    notes = (
        "My grandma is staying at our home. Her name is Sanyasamma. "
        "This is my second app which I'm building right now. "
        "I want to start up a company and be rich. "
        "My exam is coming up in February, gate examination. "
        "I want to learn guitar."
    )
    portrait = self_portrait_lines(
        notes,
        [
            ("current_activity", "building second app"),
            ("preparing_for", "GATE exam"),
            ("likes", "learning guitar"),
            ("wants_to_start", "a company"),
            ("has_feeling", "feverish feeling"),
        ],
    )
    assert ("Now", "Building a second app") in portrait
    assert ("Preparing", "GATE examination in February") in portrait
    assert ("Ahead", "Start a company, and be rich") in portrait
    assert all(label != "Learning" for label, _value in portrait)
    assert all(label != "Lately" for label, _value in portrait)
    assert family_lines([("grandmother", "Sanyasamma", notes)]) == [("Grandmother", "Sanyasamma")]
    assert family_lines([("friend", "Jathin", "my best friend Jathin")]) == []

    later = "I want to open a cafe."
    moved = self_portrait_lines(
        [
            ("2026-01-01T00:00:00", notes),
            ("2026-08-01T00:00:00", later),
        ],
        [("wants_to_start", "open a cafe", "2026-08-01T00:00:00", later)],
    )
    assert ("Now", "Building a second app") in moved
    assert ("Preparing", "GATE examination in February") in moved
    assert ("Ahead", "Open a cafe") in moved
    assert all("company" not in value.lower() for _label, value in moved)
    restated = self_portrait_lines(
        [
            ("2026-01-01T00:00:00", "My exam is coming up in February, gate examination."),
            ("2026-06-01T00:00:00", "I just said that I'm preparing for gate exam."),
        ],
        [],
    )
    assert ("Preparing", "GATE examination in February") in restated


def test_chanikya_attempt_and_manendra_work_are_single_facts():
    attempt = proposed_profile_facts("Chanikya", span_about("Chanikya", LONG_NOTE, ["Hemanth", "Jathin", "Chanikya"]))
    assert ("preparing_for", "4th attempt at SSB") in attempt
    work = "Right now he is not working. He is looking for a job. He has a tiffin shop too."
    assert ("work_status", "Not working, looking for a job") in proposed_profile_facts("Manendra", work)
