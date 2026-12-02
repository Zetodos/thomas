# External attestations for Thomas sayings 1–30

Research note for the prologue (`thomas.0`) and Coptic sayings 1–30 (Nag Hammadi Codex II order). This file is not the attestation catalog. The catalog is [`catalog.json`](catalog.json) and the saying files under [`sayings/`](sayings/). Every connection found in the sources below is kept: quotations, clear parallels, and weaker or uncertain ones. This file is not a training corpus, a gloss, or a set of translation pairs.

Sayings 0–30 of this inventory are transcribed as unit-level candidates in `sayings/thomas-000.json` through `sayings/thomas-030.json`. No spans are minted, and no phrase evidence is approved. Nothing here belongs under `data/`. Common gestures, topics, and single words are not saying parallels. A saying may have no qualifying primary reference.

## How close

Each reference is marked with one of these:

| Mark | Meaning |
| --- | --- |
| **Quotation** | The witness reproduces this saying, or a form the sources treat as that sentence |
| **Clear parallel** | The same parable, beatitude, or line, with differences noted in the paraphrase |
| **Thematic** | A shared image, idiom, or topic. Not the same saying |
| **Uncertain** | A proposed link the sources leave open, or a damaged text |
| **Formula** | Shared stock wording. Not this saying |
| **Background** | A gesture, idiom, or setting behind a clause. Not a parallel of the saying |
| **Research lead** | Named in secondary literature. The ancient passage was not checked here, so this is not a verified reference |

Unless an entry says otherwise, its secondary source is Gathercole, *The Gospel of Thomas: Introduction and Commentary* (Leiden: Brill, 2014), and the ancient wording was not re-read. “Pin `a07f920`” means the Greek was read in Open Apostolic Fathers at commit `a07f9207902d`. Verse numbers were not collated to the Vaticanus or SBLGNT pins in this pass.

Thomas manuscripts are not references. Nag Hammadi Codex II is the Coptic text of the sayings. P.Oxy. 1, 654, and 655 are direct Greek manuscripts of Thomas (PLAN.md evidence type **G**). A later saying inside Thomas is an internal repetition, not an external reference. Named testimonia that only put the book on a list (Origen, *Homilies on Luke* 1; Eusebius, *Historia ecclesiastica* 3.25.6, and the later catalogue in Gathercole, chapter 3) are not repeated under each saying.

“None” means no qualifying primary reference. Sayings 15 and 29 are in that state. A stock phrase or a common gesture is recorded only in a “checked and not retained” note.

## Sources

- Simon Gathercole, *The Gospel of Thomas: Introduction and Commentary* (Leiden: Brill, 2014), chapter 4 and the commentary on the prologue and sayings 1–30. Paraphrased. No continuous quotation.
- Arthur J. Dewey and Robert J. Miller, *The Complete Gospel Parallels* (Westar Institute; Scholars Version synopsis). Section numbers below are theirs. Their English is not copied. A section they omit is not treated as proof that no connection exists.
- Pinned Apostolic Fathers text: James Tauber and Seumas Macdonald, Open Apostolic Fathers, commit `a07f9207902d` (`apostolic-fathers`). Passages cited from 1 Clement, 2 Clement, Ignatius (Ephesians and Magnesians), the Didache, Barnabas, the Shepherd of Hermas, Polycarp’s Philippians, the Martyrdom of Polycarp, and the Epistle to Diognetus were read there. Hermas citations give that file’s paragraph numbers beside the older Similitude numbers.
- Pinned First1K selection (`first1k-koine-prose`, commit `ed91552c5253`): Epictetus `tlg0557.tlg004–005` and Philo `tlg0018.tlg001–008`. Gathercole’s commentary on these sayings does not use those works as witnesses. No First1K reference is entered below.
- P.Oxy. LXXXVII 5575, under saying 27: the editors’ restoration as reported in public discussion of that edition. The papyrus is not a manuscript of Thomas.

Verse numbers are the ordinary NT and LXX numbers. This note did not collate them to a Greek edition. The repository’s Greek NT pin is MorphGNT SBLGNT (`morphgnt-sblgnt`), not Vaticanus. This note does not supply Greek or Coptic wording.

---

## Prologue (`thomas.0`)

Dewey/Miller §413 prints the prologue with saying 1.

- **Book of Thomas the Contender**, prologue (NHC II 138.1–4). **Uncertain.** Secret words spoken by the savior to Judas Thomas, written down by Mathaias. Gathercole treats influence as probable. The scribe and the scene differ.
- **Acts of Thomas** 39. **Uncertain.** Thomas is addressed as the twin who received Christ’s hidden sayings. Gathercole takes the combination of twin, Thomas, and hidden sayings as likely influence. It is an allusion.
- **Gospel of Judas**, opening. **Uncertain.** Gathercole notes a similar cluster (hidden speech, a living Jesus, a named recipient) and says the relationship is obscure.

## Saying 1

Dewey/Miller §413. John 6:68 is only their marginal note (Peter says Jesus has words of unending life).

- **John** 8:52. **Clear parallel** of the verb only. “Will never taste death” is tied to keeping Jesus’ word. Here it is tied to finding the interpretation of these sayings. Dewey/Miller print 8:52b. Gathercole says dependence either way is not demonstrable. Provenance: standard verse number, not collated to a pinned Greek edition.
- **John** 8:51. **Formula.** “Will never see death,” again tied to keeping Jesus’ word. Same Johannine paragraph as 8:52, different verb. Dewey/Miller print it with 8:52.
- **Mark** 9:1. **Formula.** Some of those standing here will not taste death until they see the kingdom of God come with power. A deadline, not freedom from death through interpretation.
- **Matthew** 16:28. **Formula.** The same scene: not taste death until they see the Son of Man coming in his kingdom.
- **Luke** 9:27. **Formula.** The same scene: not taste death until they see the kingdom of God. No “with power,” and no Son of Man.
- **Hebrews** 2:9. **Background.** Jesus tasted death for everyone. The idiom is used of a death that happened, not of a death avoided.
- **4 Ezra** 6:26. **Background.** Gathercole cites it for a pre-Christian “taste death” idiom. The verse was not re-read in an edition, so the scope is his claim, not a checked quotation.
- **Ignatius, Ephesians** 20.2 (pinned text). **Thematic.** The eucharist is an antidote so that one does not die. Rescue from death, not this saying.
- **Mani, Epistula fundamenti** fragment 2, in Augustine, *Contra epistulam fundamenti* 11 (and *Contra Felicem* 1.1). **Uncertain.** Saving words from a living source, and a hearer who keeps them and is not liable to death. Gathercole reads this as an allusion to the prologue together with saying 1. Mani does not name Thomas.

## Saying 2

Dewey/Miller §414. Sayings 92 and 94 repeat seek/find inside Thomas.

- **Matthew** 7:7–8; **Luke** 11:9–10. **Clear parallel** for seek/find. The synoptic saying also has ask/receive and knock/open. Dewey/Miller’s note on John 15:5–8 and 16:23–24 is that ask/receive theme.
- **Deuteronomy** 4:29; **Proverbs** 8:17; **Jeremiah** 29:13. **Thematic.** Seek and you will find, older than both Thomas and the synoptics.
- **Gospel of the Hebrews**, in Clement of Alexandria, *Stromateis* 2.9.45.5 and 5.14.96.3. **Clear parallel.** One citation is expressly from the Gospel according to the Hebrews. The chain runs through seeking, finding, astonishment, ruling, and rest. The Coptic has a “troubled” step that these citations do not. Gathercole says the relationship is real and hard to define, and that Clement should not be used to rewrite Thomas’s Greek. Clement cites Plato, *Theaetetus* 155d, immediately before the Hebrews quotation, as a contrast (wonder at the start of philosophy), not as a witness to this saying.
- **Eusebius, Historia ecclesiastica** 2.13.7. **Uncertain.** A written saying used, in his report, by Simon and Helen: onlookers will be astounded. No seek/find ladder. Gathercole calls it more distant.
- **Book of Thomas the Contender** 140.41–141.2. **Uncertain.** Seeking, finding, and resting. Gathercole allows another carrier of this widely circulated saying.
- **Acts of Thomas** 136. **Uncertain.** Those who rest and, having rested, reign. Gathercole compares this with the Greek order he reconstructs for saying 2, reversed.
- **2 Clement** 5.5 (pinned text). **Thematic.** The promise of Christ is great and marvelous, and there is rest in the coming kingdom. No seek/find sequence.

## Saying 3

Dewey/Miller §415. Saying 113 is the internal doublet of the “not by watching” half.

- **Luke** 17:20–21. **Clear parallel.** The kingdom is not located by “here” or “there”; it is among you or within you. Thomas adds the sky/sea parody and “inside you and outside you.”
- **Matthew** 24:23; **Mark** 13:21. **Thematic.** Dewey/Miller note the “look, here / there” warning. It does not say where the kingdom is.
- **Deuteronomy** 30:11–14; **Romans** 10:6–8. **Clear parallel** for the rejected locations only. The word is not in heaven or beyond the sea. Gathercole takes Thomas to have combined this contrast with Luke 17:21. Tertullian, *Adversus Marcionem* 4.35, is a later writer who also combines them. Provenance: Gathercole. The verses were not re-read in a LXX or NT edition.
- **Gospel of Mary** 8.15–19. **Uncertain.** Gathercole notes another use of Luke 17:21, not a transcript of this saying.
- **(?Pseudo-)Hippolytus, Refutatio** 5.7.20. **Uncertain** for this saying. The frame is the kingdom sought within a person, and the work quoted is a gospel entitled “according to Thomas.” The quotation itself is the child saying under saying 4.
- **Augustine, De sermone Domini in monte** 2.5.17. **Uncertain.** If God’s place is imagined in the upper heavens, birds would outrank people. Gathercole, following Quispel, treats this as likely unconscious Thomasine phrasing.
- **Manichaean Psalm-Book** 160.20–21. **Clear parallel**, later. Gathercole reports a close form: the kingdom of heaven is inside us and outside us.
Not retained as saying parallels: the Delphic “know yourself,” and the passages Gathercole cites from the Testimony of Truth, the Teaching of Silvanus, Clement’s *Excerpta ex Theodoto* 78.2 and *Stromateis* 5.4.23.1, Sextus, *Sentences* 398, Galatians 4:9, and 1 Corinthians 13:12. Those are the common self-knowledge maxim or the common “known by God” clause. The Greek of saying 3, where it survives, does not have a “you will be known” limb.

## Saying 4

Dewey/Miller §416 prints only the reversal clause.

- **Mark** 10:31; **Matthew** 19:30 and 20:16; **Luke** 13:30. **Clear parallel** for “many of the first will be last, and the last first.” The old man and the seven-day-old child have no synopsis column.
- **(?Pseudo-)Hippolytus, Refutatio** 5.7.20. **Quotation of the title.** The Naassenes are said to pass on a statement in the gospel entitled “according to Thomas.” That naming is explicit. Edition cited by Gathercole §3.1: Paul Wendland, *Hippolytus Werke* III, GCS 26 (Leipzig: Hinrichs, 1916), p. 83. Provenance: Gathercole’s quotation of Wendland. Wendland was not opened separately.
- **Same passage, Refutatio** 5.7.20–21. **Uncertain alignment with extant logion 4.** The words attached to that title are: the one who seeks me will find me in children from seven years old, hidden and appearing in the fourteenth aeon. Hippolytus says this is Hippocrates, not Christ. Extant logion 4 is an old man asking a child of seven days about the place of life, plus the first/last clause. Shared items are seeking/finding and a child counted in sevens. The age, the speaker, and the fourteenth aeon are not in the Coptic or in the surviving Greek of logion 4. Gathercole reports Attridge’s caution: this may be a garbled form of saying 4, not a second edition. The title citation and the alignment with the extant saying are separate facts.
- **Manichaean Psalm-Book** 192.2–3. **Uncertain**, later. Grey-haired old men instructed by little children.

## Saying 5

Dewey/Miller §417.

- **Mark** 4:22; **Matthew** 10:26; **Luke** 8:17 and 12:2. **Clear parallel.** Nothing hidden will fail to be revealed. Thomas prefixes “know what is in front of you.”
- **Kephalaia of the Teacher** 163.28–29. **Quotation**, later. Gathercole reports a saying introduced as the savior’s allusion: understand what is before your faces, and what is hidden from you will be revealed.
- **Oxyrhynchus shroud** (published by H.-C. Puech, 1955; palaeographically fifth or sixth century). **Quotation** of the clause the Coptic lacks. Puech’s text is a “Jesus says” line that nothing buried will fail to be raised, matching the Greek form. Gathercole reports that the object’s location after Puech is unknown, so the witness is the published transcription.
- **2 Clement** 16.3 (pinned text). **Thematic.** At the judgment, hidden and open deeds appear. Not this saying’s wording.

## Saying 6

Dewey/Miller §418 prints the hidden/revealed tail with the same synoptic set as saying 5, and prints the “do not lie / do not do what you hate” reply without a synoptic column. Saying 14 continues the fasting, prayer, and alms questions inside Thomas.

- **Tobit** 12:8; **Matthew** 6:1–18; **2 Clement** 16.4 (pinned text). **Thematic.** Fasting, prayer, and almsgiving are the cluster the disciples ask about. 2 Clement ranks them as goods. Thomas’s answer sets them aside.
- **Didache** 8.1–3; **Shepherd of Hermas**, *Similitude* 5.1 (pinned text 22.1.1–5) and *Vision* 3.1. **Thematic.** Gathercole cites these for debates about how to fast and pray. They are the practice behind the question. *Vision* 3.1 was not re-read as a parallel of the answer.
- **Exodus** 20:16. **Thematic.** Do not bear false witness, beside “do not lie.”
- **Didache** 1.2 (pinned text). **Clear parallel.** Whatever you would not want done to you, do not do to another. Thomas’s reply is “what you hate, do not do.”
- **Tobit** 4:15; Western text of **Acts** 15:20 and 15:29; **Aristides, Apology** 15; **Theophilus, To Autolycus** 2.34. **Formula**, not rechecked. Gathercole’s note on saying 6 lists them, with the Didache, as carriers of the negative rule. Those four texts were not opened here, so they are not verified references.
- **Acts of Thomas** (Syriac). **Research lead, not a verified reference.** R. H. Connolly, “A Negative Golden Rule in the Syriac Acts of Thomas,” *JTS* 36 (1935) 353–356, cited by Gathercole on saying 6. The Syriac was not re-read, and no chapter of the Acts is checked here.
- **Mark** 4:22; **Matthew** 10:26; **Luke** 8:17 and 12:2. **Clear parallel** for the closing “nothing hidden” lines, as in saying 5.

## Saying 7

Dewey/Miller print no gospel parallel.

- **Didymus the Blind, Commentary on the Psalms**, on Psalm 43:12. **Partial quotation of the curse half only.** Edition cited by Gathercole: M. Gronewald, *Didymos der Blinde: Psalmenkommentar*, vol. 5 (Papyrologische Texte und Abhandlungen 12; Bonn: Habelt, 1970), pp. 138–140. Provenance: Gathercole’s report of that edition. Gronewald was not opened separately. Scope: “woe to the person whom a lion eats,” plus a following sentence in which a rational person fed by a savage power becomes a lion. This Psalms passage does not name Thomas. Didymus names a gospel according to Thomas in a different work, the Ecclesiastes commentary (Gathercole §3.6). The blessing on the lion that becomes human is not in the Psalms extract. This Greek clause does not replace or correct the Coptic saying.

## Saying 8

Dewey/Miller §419. The “ears to hear” tag (Matthew 11:15; 13:9; 13:43; Mark 4:9; 4:23; Luke 8:8; 14:35, and elsewhere in Thomas) is **thematic**. It is a refrain, not a parallel of the parable.

- **Matthew** 13:47–50. **Clear parallel** as the fishing parable Dewey/Miller print. Matthew’s dragnet gathers every kind and the catch is sorted. Thomas’s fisherman keeps one large fish and throws the small ones back. Gathercole calls the form quite different.
- **Clement of Alexandria, Stromateis** 1.1.16.3 and 6.11.95.3. **Uncertain.** Gathercole says the differences are numerous. He reports Bauer’s view that *Stromateis* 1.1.16.3 quotes a proverb also used by Thomas.
- **Abercius epitaph**, lines 13–14. **Uncertain.** Christ as a huge pure fish. Gathercole lists it among distant fish images.

## Saying 9

Dewey/Miller §420.

- **Mark** 4:3–8; **Matthew** 13:3–8; **Luke** 8:5–8. **Clear parallel.** The sower, the path and the birds, rocky ground, thorns, and good soil. Yields differ, and Thomas mentions worms in the thorns. The synoptic allegorical interpretation (Mark 4:13–20 and parallels) is not in this saying.
- **1 Clement** 24.5 (pinned text). **Thematic.** “The sower went out and cast each of the seeds into the earth,” then the seed dies and rises, as an argument for resurrection. One line of sowing, not the four soils.
- **Justin, Dialogue with Trypho** 125; **Infancy Gospel of Thomas** 11.1; **P.Egerton** 2, fragment 2 verso. **Uncertain.** Gathercole lists the Dialogue with 1 Clement 24.5, and marks the other two only as possible. Dialogue 125 was not re-read here.
- **Apocryphon of James** 8.3. **Uncertain.** A parable titled “The Seed.” Gathercole does not claim it copies this version.
- **Hippolytus, Refutatio** 5.8.28–29. **Uncertain.** A Naassene interpretation of the sower parable. Gathercole does not claim they are interpreting Thomas rather than the synoptic parable.

## Saying 10

Dewey/Miller §421. Sayings 16 and 82, which they print beside it, are internal.

- **Luke** 12:49. **Clear parallel.** Fire cast on the earth. Luke adds a wish that it were already kindled. Thomas speaks of guarding the fire until it blazes, without that wish. Gathercole calls this a close parallel.

## Saying 11

Dewey/Miller §422 prints only the first clause.

- **Mark** 13:31; **Matthew** 24:35; **Luke** 21:33. **Clear parallel.** Heaven and earth will pass away, set against the permanence of Jesus’ words. Thomas says this heaven and the one above it will pass away, and has no “my words will not pass away.”
- **2 Clement** 16.3 (pin `a07f920`). **Partial.** Some of the heavens, and the whole earth, melt on the day of judgment. More than one heaven is in view. It is not the two-heaven sentence, and it adds the earth.
- **(?Pseudo-)Hippolytus, Refutatio** 5.8.32. **Uncertain.** A Naassene line about eating what is dead and making it live, then “what will you do?” Gathercole says the contents differ and that the syntax may still illuminate Thomas’s eating clause.
- **Genesis** 2:21–24. **Thematic.** Gathercole reads “when you were one you became two” against the creation of the woman and against “the two become one flesh,” reversed. Background, not a citation of the saying.

Checked and not retained for saying 11: Matthew 5:18 and Luke 16:17 (the law remains until heaven and earth pass), 2 Peter 3:10, Revelation 21:1, Hebrews 1:10–12, and Revelation 6:14. Those use passing or perishing heavens without the two-heaven sentence. Revelation 6:14 is closer to the roll-up image in saying 111, which is outside this file. The Apocryphon of James opening was checked only as a secret-book frame for the prologue and was not added: a secret book written by James is not the Thomas incipit, and no edition was collated.

## Saying 12

Dewey/Miller print no gospel parallel of Jesus’s statement about James.

**Historical context, not a quotation of this saying.** Matthew 16:18–19 commissions Peter. It does not attest a saying about James. The same limit covers the James-as-leader notices in Pseudo-Clementine Recognitions 1.43, Clement’s *Hypotyposeis* as quoted by Eusebius, *Historia ecclesiastica* 2.1.2–4, Hegesippus in Eusebius, *Historia ecclesiastica* 2.23, and the private resurrection appearance in the Gospel of the Hebrews as cited by Jerome, *De viris illustribus* 2. Galatians 1:19 and 2:9, Acts 15, and Josephus, *Antiquities* 20.200, are the same kind of context. They are not entered as parallels. Mark 9:31–34 is a departure-and-rank scene with different answers and a different cast.

**“For the sake of” plus creation.** These share that clause shape. None names James, and none is a saying of Jesus about a successor.

- **Shepherd of Hermas**, *Vision* 1.1.6 (pin `a07f920`, paragraph 1.1.6). **Partial.** God created and increased what exists for the sake of the holy church. The beneficiary is the church, not James.
- **Epistle to Diognetus** 10.2 (pin `a07f920`). **Partial.** God made the world for the sake of human beings. The beneficiary is humanity, not James.
- **2 Baruch** 14.18–19 and 15.7; **Sifre Deuteronomy** §47 (on 11:21); **Babylonian Talmud, Sanhedrin** 98b; **Aristides, Apology** 1; **Proverbs** 10:25. **Research leads.** Gathercole cites them for creation for the righteous, for an individual, or for the world. None of those texts was re-read here, so they are not verified references.

Quispel’s proposal, which Gathercole reports, that an editor joined a Hebrews saying (12) to an Egyptians saying (13), is a source theory, not an extant reference.

## Saying 13

Dewey/Miller §423 prints the “compare me” question and the three answers. John 1:40–41 is their marginal note (Andrew tells Peter they have found the Messiah).

- **Mark** 8:27–33; **Matthew** 16:13–23; **Luke** 9:18–22. **Clear parallel** of the scene. Jesus asks who people say he is; Peter answers. Here Jesus asks the disciples to compare him. The answers are a righteous angel (Peter), a wise philosopher (Matthew), and an ineffable master (Thomas). No messianic confession, and no “get behind me, Satan.”
- **Acts of Thomas** 47. **Clear parallel.** Jesus speaks three words to Thomas in private, which he will not tell the others. Gathercole treats this as likely influence. The threat that fire would come from the stones is Thomas’s, not the Acts’.

## Saying 14

Dewey/Miller §424 (the trio), §425 (eat what is offered and heal), §426 (what defiles).

- **Matthew** 6:2, 5, 16. **Thematic**, and a contrast. Do alms, prayer, and fasting without showing off. Thomas says doing them brings sin, condemnation, and harm.
- **2 Clement** 16.4 (pinned text). **Thematic.** The same trio, ranked as goods. See saying 6.
- **Luke** 10:8–9. **Clear parallel.** When you enter a town and they receive you, eat what is set before you and heal the sick. Thomas adds “any region” and “walk in the countryside.”
- **1 Corinthians** 10:27. **Clear parallel** for the food clause. Eat whatever is set before you, in Paul’s discussion of idol meat. Gathercole notes that Luke and Thomas are closer to each other than either is to this verse alone.
- **Matthew** 10:7–8. **Thematic.** Mission speech: announce the kingdom and heal. Dewey/Miller print it beside the mission half. Thomas does not say “the kingdom has come near” in this clause.
- **Mark** 7:15; **Matthew** 15:11. **Clear parallel.** What goes into the mouth does not defile; what comes out does. The synoptic explanation (Mark 7:18–23 / Matthew 15:17–20) is not in this saying.

## Saying 15

None. Dewey/Miller print no gospel parallel, and no qualifying primary reference was found.

Checked and not retained: Gathercole’s prostration list (Genesis 17:3, Leviticus 9:24, Numbers 14:5 and 16:4, 16:22, 16:45, and 22:31, Joshua 5:14 and 7:6, 1 Chronicles 21:16, 2 Chronicles 20:18, Ezekiel 1:28, 3:23, 9:8, 11:13, 43:3, and 44:4, Matthew 17:6 and 26:39, Luke 5:12, 2 Samuel 14:4 and 14:22) is the ordinary gesture of falling on one’s face. Job 14:1, 15:14, and 25:4, and Matthew 11:11 / Luke 7:28, use “born of woman” as a stock phrase for a human being or for John the Baptist. Neither the gesture nor that stock phrase is this saying.

## Saying 16

Dewey/Miller §427.

- **Matthew** 10:34–36; **Luke** 12:51–53. **Clear parallel.** Not peace but a sword (Matthew) or division (Luke); a household split, including father against son. Thomas adds fire and war, keeps Luke’s three-against-two count, and ends with the divided standing as solitary. Matthew’s daughter and daughter-in-law lines are not in Thomas.
- **Micah** 7:6. **Thematic.** The family split behind Matthew 10:35–36 and Luke 12:53, not an independent citation of Thomas.
- **Luke** 12:49. **Thematic** for the fire word. That verse is the closer parallel to saying 10.
- **Isaiah** 11:1–10. **Thematic.** The expectation that the Messiah brings peace, which the saying says people wrongly hold.
- **Mark** 13:12. **Clear parallel** of household betrayal. Brother against brother, and children against parents. It lacks the “I have come” frame.

## Saying 17

Dewey/Miller §428.

- **Isaiah** 64:3 (often 64:4 in English Bibles). **Formula.** Gathercole treats this as raw material for the eye/ear sentence that later appears in 1 Corinthians 2:9. Not re-read in a LXX edition. Scope he claims: what eye has not seen and ear has not heard.
- **Isaiah** 65:16. **Background.** Gathercole pairs it with 64:3 as further raw material (“former troubles are forgotten”). Not the eye/ear/heart triad, and not re-read here.
- **Pseudo-Philo, Liber antiquitatum biblicarum** 26.13. **Clear parallel** of the eye/ear/heart triad. Independent of Thomas on Gathercole’s dating. Not attributed to Jesus, and without “hand has not touched.”
- **1 Corinthians** 2:9. **Clear parallel.** Eye has not seen, ear has not heard, nor has it entered the human heart, what God has prepared for those who love him. Paul introduces it as scripture. Thomas makes Jesus the giver and adds what no hand has touched. PLAN.md §3.2 already states that this is not proof Paul quoted Thomas.
- **1 Clement** 34.8 (pinned text). **Clear parallel.** Eye has not seen, ear has not heard, and it has not come up on the human heart, what the Lord has prepared for those who wait for him. No hand, and not attributed to Jesus.
- **2 Clement** 11.7 (pin `a07f920`). **Clear parallel.** The same triad, as the promises the righteous will receive. No hand. Scope: the eye, ear, and heart clauses only.
- **2 Clement** 14.5 (pin `a07f920`). **Formula only.** No one can declare or speak what the Lord has prepared for his elect. That “prepared” clause is in 1 Corinthians 2:9 and 1 Clement 34.8. It is not in Thomas 17. Do not treat 14.5 as a parallel of a Thomas clause Thomas does not have.
- **Martyrdom of Polycarp** 2.3 (pin `a07f920`). **Clear parallel.** Goods kept for those who endure, which ear has not heard, eye has not seen, and which have not come up on a human heart. Scope: the triad. No hand.
- **Acts of Peter** 39. **Clear parallel** for ascribing the unseen gift to Jesus, on Gathercole’s report. Grant and Freedman, as quoted on the earlychristianwritings saying-17 page, also place this attribution in Acts of Peter 39 (and Martyrdom of Peter 10). The Acts were not re-read here. Provenance: Gathercole, chapter 4, and that secondary report. Scope claimed by them: Jesus as the one who shows what eye has not seen. Not rechecked.
- **Matthew** 13:16–17. **Thematic.** Blessed are the eyes that see and the ears that hear; prophets and righteous people longed to see and hear and did not. This is privileged sight and hearing, not the negative “no eye has seen, and I will give it to you” sentence. Provenance: Funk’s parallel list on earlychristianwritings.com/thomas/gospelthomas17.html. The verse was not collated to a pinned Greek edition.
- **Luke** 10:23–24. **Thematic.** The same blessed-eyes saying: kings and prophets wanted to see and hear what the disciples see and hear, and did not. Same limit as Matthew 13:16–17. Same Funk list. Not a form of Thomas 17.
- **Dialogue of the Savior** 57 (NHC III,5, about 139.20–140.9). **Uncertain**, and the relevant line is damaged. Koester and Pagels, in the introduction to Stephen Emmel’s edition, say sections 56–57 answer a question about the dead and the living with the saying known from Thomas 17 and 1 Corinthians 2:9. The English of the damaged answer, in the Claremont translation as edited for the Gnostic Society Library, is that the questioner asked about a saying which an eye has not seen, and which the speaker has not heard except from the questioner. The four Thomas clauses are not intact there. Provenance: that introduction and Funk’s label “DialSav 57.” The Coptic was not collated.
- **Gospel of Judas** 47.10–13 (Codex Tchacos). **Formula**, partial. The line numbers are the citation in the title of the *New Testament Studies* article Jake named (the article itself was not read). The English of Codex Tchacos page 47 in Rodolphe Kasser, Marvin Meyer, and Gregor Wurst, *The Gospel of Judas* (Washington: National Geographic, 2006), is a great invisible Spirit which no eye of an angel has seen and no thought of the heart has comprehended, and which was never called by a name. Scope of that English: angelic eye and heart, plus namelessness. No ear, no hand, and not “I will give you.” Neighboring restorations in that edition are marked tentative. The Coptic lines 10–13 were not collated, so the match of those line numbers to that clause is the article’s claim, not a check made here.
- **Prayer of the Apostle Paul** (NHC I,1), lines 25–29 in Funk’s numbering. **Formula**, partial. Funk’s saying-17 list gives those lines. Meyer’s note in the 2006 Judas volume compares a request for what eyes of angels have not seen, what ears of rulers have not heard, and what has not arisen in the human heart. Scope of that report: eye, ear, and heart, with angels and rulers as the subjects. No hand, and not “I will give you.” The Coptic of NHC I was not re-read. Provenance: Funk’s list and Meyer’s footnote. Secondary.
- **1 John** 1:1. **Uncertain.** What was heard, seen, and touched. Some scholars, whom Gathercole reports and doubts, read Thomas’s “hand” as a rebuttal of this verse.
- **Manichaean fragments** M 789 = M 551, and Sogdian So 18220. **Later reception, not part of the early shared tradition.** Separate from 1 Corinthians 2:9, 1 Clement 34.8, and 2 Clement 11.7. Gathercole says the Middle Iranian copies keep Jesus as giver and the hand, and the Sogdian copy keeps the hand without Jesus as giver. Those fragments were not re-read here. Provenance: Gathercole, chapter 4, citing Funk and Nagel. Surviving scope is his report, not a collation. This does not override the Coptic saying.

## Saying 18

Dewey/Miller print no gospel parallel.

- **Gospel of Philip** 68.22–24. **Uncertain.** No death while Eve was still in Adam. Gathercole sets this beside a deathless beginning. It does not say that the end will be where the beginning is.

Saying 49 repeats the return to the beginning inside Thomas. The “will not taste death” clause repeats the idiom of saying 1.

## Saying 19

Dewey/Miller print no gospel parallel. The three pieces do not travel as a set.

**Beatitude: one who came to be before coming to be.**

- **Irenaeus, Demonstration** 44. **Uncertain.** A beatitude, “blessed is the one who was, before he became human,” attributed to Jeremiah. Gathercole does not treat influence from Thomas as proven.
- **Lactantius, Divine Institutes** 4.8.1. **Partial, and not a Thomas citation.** Checked in the Latin of Brandt and Laubmann, CSEL (Vienna: Gerold, 1890), as printed on la.wikisource.org and the Perseus/CTS text of that edition. At 4.8.1 Lactantius attributes to Jeremiah both “before I formed you in the womb, I knew you” and “blessed is the one who was, before he was born,” and he says the second happened to no one except Christ. Scope: one beatitude, ascribed to Jeremiah, applied to Christ alone. Thomas 19 uses the beatitude of the disciple, not of Christ alone, and does not name Jeremiah.
- **Gospel of Truth** 27.30–28.4. **Uncertain.** Gathercole calls this a looser parallel of the same beatitude.
- **Gospel of Philip** 64.9–12. **Quotation.** “The Lord said, blessed is the one who is, before he came into being.” Gathercole calls a literary relationship probable if Philip is later than Thomas.

**Stones that will serve you.**

- **Matthew** 3:9 / **Luke** 3:8; **Luke** 19:40; **Matthew** 4:3 / **Luke** 4:3. **Thematic.** God can raise children from stones; stones might cry out; stones might become bread. None of them says the stones will minister to disciples who listen.

**Five trees in paradise.**

- **Manichaean Psalm-Book** 161.17–29. **Uncertain**, later. A damaged line, trees in paradise, summer and winter, in a context of fives. Gathercole treats it as a quotation. The numeral itself is not on the line.
- **2 Jeu** 50. **Clear parallel**, later. “Five trees of the Treasury of the Light, which are the unmoved trees.” Gathercole calls this one of the clearer Bruce Codex contacts. Other five-tree passages in the Kephalaia and in Theodore bar Konai use the number for a different myth. Philo, *De plantatione* 36, which Gathercole mentions, does not number the trees five, and that work is outside the First1K pin.

## Saying 20

Dewey/Miller §429.

- **Mark** 4:30–32; **Matthew** 13:31–32; **Luke** 13:18–19. **Clear parallel.** The kingdom compared to a mustard seed that becomes a shelter for the birds. Yield, size, and whether it is called a tree differ. Gathercole notes disagreement on whether Thomas is nearest Mark.
- **Clement, Excerpta ex Theodoto** 1, and **Hippolytus, Refutatio** (the pneumatic “mark”). **Uncertain.** Interpretations of the mustard seed. They do not show that those writers knew Thomas’s version.
- **Dialogue of the Savior** 144.5–8. **Uncertain.** Gathercole calls the line too elliptical to interpret.
- **Shepherd of Hermas**, *Similitude* 8 (pinned text 25.1.1). **Uncertain.** A great willow shelters those called in the Lord’s name and is identified as God’s law. A different plant and a different parable.

## Saying 21

Dewey/Miller §430 (the thief) and §431 (the harvest). They do not print Mary’s question or the children in a field not their own. Saying 103 is an internal doublet of the thief.

- **Matthew** 24:43–44; **Luke** 12:39–40. **Clear parallel.** If the householder had known when the thief was coming, he would have watched. Thomas turns the picture into a warning to be on guard against the world. Luke 12:33, which Gathercole lists with 12:39, is the treasure “where no thief approaches” (**thematic**).
- **1 Thessalonians** 5:2, 4; **2 Peter** 3:10; **Revelation** 3:3; 16:15. **Thematic.** The day of the Lord as a thief. These verses do not contain the householder. Gathercole also notes Pistis Sophia 121 for unexpected death.
- **Mark** 4:26–29. **Clear parallel.** The seed grows, and when the grain is ripe the sickle is sent because the harvest has come. Dewey/Miller print 4:29. The growing-seed verses are the same parable.
- **Ephrem, Commentary on the Diatessaron** 18.7. **Uncertain.** One shared phrase, “house of his kingdom/domain.” Gathercole says it need not be an Aramaism.
- **Gospel of Mary** 15.1–5. **Uncertain.** A power that wants to claim the soul. A comparison for the threat, not a parallel text.
- **Shenoute.** **Research lead, not a verified reference.** Gathercole, chapter 4, reports D. W. Young, “The Milieu of Nag Hammadi: Some Historical Considerations,” *Vigiliae Christianae* 24 (1970) 127–137 (132–134), as arguing for a possible use of saying 21. No Shenoute passage is quoted or checked here.

## Saying 22

Dewey/Miller §432 prints only the nursing babies, not “make the two one.”

- **Mark** 10:13–16; **Matthew** 19:13–15; **Luke** 18:15–17. **Clear parallel** for the children. Let the children come; the kingdom belongs to such as these. Luke, like Thomas, says babies. Thomas specifies that they are nursing, and does not narrate the disciples’ rebuke.
- **Mark** 9:33–37; **Matthew** 18:1–5; **Luke** 9:46–48; **Matthew** 18:3. **Clear parallel.** Become like a child, or receive the kingdom as a child. Dewey/Miller note Matthew 18:3.
- **2 Clement** 12.2–6 (pinned text). **Quotation** of the two-one form, under a different question (when the kingdom will come). The Lord says: when the two are one, the outside as the inside, and the male with the female neither male nor female. 2 Clement explains this ethically. The inside/outside pair is shared (12.2 and 12.4). 2 Clement does not have Thomas’s above/below pair, or the replacement of eye, hand, foot, and image. Gathercole says the literary order among the earliest forms is very hard to settle. 2 Clement does not name Thomas.
- **Gospel of the Egyptians**, the named carrier. **Partial.** Julius Cassian cites it, and Clement quotes that citation at *Stromateis* 3.13.92.2. Provenance: Gathercole. The Stromateis Greek was not re-read here. Overlapping clauses he reports are “make the two one” and male/female. The carrier is the Gospel of the Egyptians, not Thomas. Direction is unclear. The above/below and eye/hand/foot clauses are not part of this citation.
- **Gospel of Philip** 67.30–34. **Clear parallel.** “I have come to make the things below like the things above, and the things outside like those inside.” Gathercole notes that the other versions do not combine below/above with inside/outside, and that those two pairs are adjacent in both Thomas and Philip.
- **Martyrdom of Peter** 9 (Acts of Peter 38). **Clear parallel.** A shared “unless you make…” condition and a shared “above like the below,” which 2 Clement and the Egyptians citation lack.
- **Acts of Philip** 140. **Uncertain**, and later. Gathercole says the above/below line here depends on the Martyrdom of Peter.
- **Galatians** 3:28. **Thematic.** “No male and female” in Christ, without the “make the two one” chain.
- **Mark** 9:43–48; **Matthew** 5:29–30; 18:8–9. **Partial.** The same three members, eye, hand, and foot, tied to entering the kingdom. The synoptic sentence says to cut the member off. Thomas says to put a new member in its place. Those are different sentences. Not retained: Exodus 21:24, Leviticus 24:20, and Matthew 5:38, the talion formula. A shared “in place of” is not enough. Also not retained: 2 Maccabees 7:11, Odes of Solomon 21.4, and Treatise on the Resurrection 48.1–3, which are general talk of restored or living limbs.

## Saying 23

Dewey/Miller print no gospel parallel.

- **Deuteronomy** 32:30; **Jeremiah** 3:14; **Ecclesiastes** 7:28. **Thematic.** One against a thousand, or one from a town and two from a clan, or one person in a thousand. The numerical pattern, not an election saying spoken by Jesus.
- **Matthew** 22:14. **Thematic.** Many are called, few are chosen.
- **Plato, Phaedo** 69C; **Sextus, Sentences** 243; **Asclepius** 22 (Nag Hammadi VI 65.38–66.5). **Thematic.** Few initiates among many bearers, or a small saved remnant. Gathercole cites these for the scarcity theme, not for the 1-in-1,000 wording.
- **Irenaeus, Adversus haereses** 1.24.6; **Epiphanius, Panarion** 24.5.4. **Clear parallel** of the numbers. A report about Basilides: one out of a thousand and two out of ten thousand understood the truth. Not attributed to Jesus or to Thomas.
- **Origen, Peri Pascha** 2.6.3. **Uncertain.** “As it says, I suppose, one out of a thousand and two out of ten thousand,” identified with the apostles. A Thomasine source is possible and not sure.
- **Kephalaia of the Teacher** 285.24–25. **Quotation**, later. Gathercole treats “I have chosen you, one from a thousand, two from ten thousand” as an apparent quotation.
- **Parthian** M 763. **Clear parallel**, later. Mani says the elect are one from a thousand and two from ten thousand.
- **Mandaean Prayers** 90. **Uncertain.** Gathercole notes a possible echo of the same numbers with election.
- **Right Ginza** 305 and 307. **Thematic.** The numbers without the election frame.

## Saying 24

Dewey/Miller §433. The “ears to hear” tag is the refrain noted under saying 8. Saying 61:5 is their internal cross-reference.

- **Matthew** 6:22–23; **Luke** 11:34–36. **Thematic.** The eye is the body’s lamp. Dewey/Miller print this as the parallel. Thomas’s saying is about a person of light who illuminates the whole world. The eye is not the subject.
- **John** 13:36; 14:3–5. **Thematic.** The disciples ask where Jesus is going, or ask to be shown the way. A public parallel list pairs saying 24’s question with John 13:36. Gathercole treats “the place where you are” as another realm, and says the light saying does not answer the question directly.
- **Matthew** 5:14–16; **John** 8:12 and 9:5. **Thematic.** A light that lights the world, or Jesus as the light of the world. Gathercole calls the Johannine line reminiscent.
- **John** 11:9–10; **Dialogue of the Savior** 125.18–126.1. **Uncertain.** Walking in the day; an inner light. Gathercole calls these more remote.
- **Pseudo-Macarius, Homilies** 9.2.1. **Uncertain.** A “the Lord said” exhortation: if you are a light to the body, the whole body of the world is lit. Gathercole notes that both texts illuminate the world. Grosso, as Gathercole summarizes him, does not rank this among the strongest Macarian contacts.

## Saying 25

Dewey/Miller §434 prints the double love command.

- **Leviticus** 19:18; **Matthew** 22:39; **Mark** 12:31; **Luke** 10:27; **James** 2:8. **Partial.** Love your neighbor as yourself. Thomas says love your brother as your soul. Both the person and the measure differ.
- **Didache** 1.2 (pin `a07f920`). **Partial**, and a different measure. Love the neighbor as yourself, then the negative rule. “As yourself” is not “as your soul” and not “more than your soul.”
- **Didache** 2.7 (pin `a07f920`). **Partial.** Love some people more than your soul (ὑπὲρ τὴν ψυχήν σου). The measure is “more than,” not “as.” The object is “some,” not “your brother.”
- **Barnabas** 19.5 (pin `a07f920`). **Partial.** Love your neighbor more than your soul (ἀγαπήσεις τὸν πλησίον σου ὑπὲρ τὴν ψυχήν σου). Neighbor, not brother. “More than,” not “as.”
- **Deuteronomy** 32:10; **Psalm** 17:8; **Proverbs** 7:2. **Formula.** Kept as the pupil of the eye. The stock simile, not the love command.
- **Barnabas** 19.9 (pin `a07f920`). **Partial** of the simile only. Love, as the pupil of your eye, everyone who speaks the word of the Lord to you. The object is the one who speaks the Lord’s word, not “your brother.” This is a different sentence from 19.5.
- **Genesis** 4:9. **Uncertain.** Gathercole notes Plisch’s suggestion that “guard him” answers “am I my brother’s keeper?”

## Saying 26

Dewey/Miller §435.

- **Matthew** 7:3–5; **Luke** 6:41–42. **Clear parallel.** The speck in the brother’s eye and the beam in one’s own. Gathercole notes that the Greek of Thomas, where it survives, matches the synoptic conditional shape more closely than the Coptic does.
- **Irenaeus, Adversus haereses** 4.30.3. **Clear parallel.** Irenaeus tells Marcionites to take the speck from their own eye before blaming Israel for despoiling the Egyptians. A patristic use of the shared sentence, not a citation of Thomas by name.

## Saying 27

Dewey/Miller print no gospel parallel. The Greek of this saying on P.Oxy. 1 is Thomas itself. The Coptic lacks “of God” in the kingdom clause; that variant belongs in the fragment notes.

- **Clement of Alexandria, Stromateis** 3.15.99.4 and *Eclogae propheticae* 14.1. **Clear parallel** of the phrase. Those who fast from the world, set beside making oneself a eunuch for the kingdom, and fasting from worldly things. Clement does not name Thomas and does not mention the Sabbath clause. Gathercole’s chapter 4 leaves even indirect influence open.
- **P.Oxy. LXXXVII 5575.** **Uncertain**, and not a manuscript of Thomas. Edition: *The Oxyrhynchus Papyri*, vol. 87 (London: Egypt Exploration Society, 2023), no. 5575. That volume was not opened here. Secondary reports: Tony Burke, NASSCAL e-clavis “Papyrus Oxyrhynchus 5575” (created September 2023), and Michael W. Holmes, textandcanon.org, 13 September 2023. Scope they describe on the recto: a damaged death clause (editors compare saying 63 and Luke 12), a “do not worry” clause (Matthew 6:25 / Luke 12:22 / saying 36), then a fast-from-the-world condition and a further condition about the world and the Father. **Conjectural restoration:** the fasting words, “from the world,” and the kingdom apodosis are editorial supplements. The verb of the second condition is not preserved. Do not cite those supplements as surviving text. The verso is the lilies material and belongs with saying 36.
- **Barnabas** 3.1–3 and 15 (pinned text). **Thematic.** Isaiah’s true fast, and a sabbath that is not the present sabbath but an eschatological one.
- **Ignatius, Magnesians** 9.1 (pinned text). **Thematic.** People no longer “sabbatize” but live by the Lord’s day. Gathercole cites the verb. The saying requires observing the sabbath as a sabbath.
- **Leviticus** 23:32; 26:34–35; **2 Chronicles** 36:21. **Thematic.** Gathercole cites these for “sabbath” used with its cognate, the shape of “observe the sabbath as a sabbath.” They are about the weekly or land sabbath, not this condition for seeing the Father.
- **Hebrews** 3–4. **Thematic.** The sabbath rest of the people of God. Gathercole says Thomas’s abstinence differs from that eschatological reading.
- **Gospel of Truth** 32.27–30. **Uncertain.** The sabbath as the day from above that has no night. Gathercole cites it as another sense of “sabbath,” not as this saying.
- **Shepherd of Hermas**, *Similitude* 5.1 (pinned text 22.1.3–5). **Thematic.** The ordinary fast is useless; the true fast is to do no evil and keep the commandments. No “fast from the world,” and no sabbath.
- **Liber Graduum** (late fourth or early fifth century). **Uncertain**, later. Gathercole reports Baker’s observation that “fasting to the world” occurs several times there, and he judges the influence slender and perhaps indirect.

## Saying 28

Dewey/Miller print no gospel parallel.

- **1 Timothy** 3:16; **Barnabas** 5.6, 6.7, 6.9, 6.14 (pinned text). **Thematic.** Manifested in flesh. Barnabas 5.6 says it was necessary that he be manifested in flesh. The rest of this saying — standing in the world, finding everyone drunk, blindness of heart — is not in these passages.
- **Luke** 24:36. **Thematic.** The risen Jesus stands in the midst of the disciples. Gathercole distinguishes that from standing in the midst of the world. Matthew 18:20 is the presence saying under saying 30.
- **Isaiah** 55:1; **Matthew** 5:6. **Thematic.** Thirst as the recognition of need. Gathercole treats drunkenness here as ignorance, and points to the same metaphor in the Book of Thomas the Contender 139.37, the Apocryphon of James 3.9, and, for a delusion, Revelation 17:2 and 18:3.
- **Job** 1:21; **Ecclesiastes** 5:15; **1 Timothy** 6:7; **Polycarp, Philippians** 4.1 (pinned text). **Thematic.** Nothing is brought into the world, and nothing is carried out. Gathercole says Thomas turns that proverb toward lack of knowledge. Isaiah 53:11 is only his tentative comparison for a soul in pain.
- **Acts of John** 39. **Uncertain.** “You are blinded in your hearts and cannot recover sight.” Gathercole says the pairing of heart and sight is common, so influence is possible and not secure.

## Saying 29

None. Dewey/Miller print no gospel parallel.

Checked and not retained: Gospel of Philip 56.20–26 and Authoritative Teaching 27.25–27 are the commonplace that a soul lives in poverty. Genesis 2:7 is a proposed allusion Gathercole does not adopt. Mark 6:6, Matthew 8:10, and Luke 7:9 only show that Jesus can be amazed. Amazement is not this saying.

## Saying 30

Dewey/Miller §436. The Greek papyrus is Thomas. It places the stone-and-wood clauses here; the Coptic places them in saying 77. That division is documented in [`greek-thomas-fragment-divergences.md`](../greek-thomas-fragment-divergences.md). The Greek letters are damaged. Gathercole records rival restorations (“they are gods” / “they are godless”) and treats the Coptic “three gods” as likely scribal. This list does not decide the restoration.

- **Matthew** 18:20. **Clear parallel.** Where two or three are gathered in Jesus’ name, he is there among them. The Greek form, on Gathercole’s reading, does not claim Jesus’ presence for the three, and claims it for one person alone. The Coptic claims presence for two or for one. “In my name” is absent.
- **Clement of Alexandria, Stromateis** 3.10.68–70. **Uncertain.** Interpretations of Matthew’s “three,” including one in which the demiurge is with husband, wife, and child, and the savior is with the single elect. Gathercole says some relationship is almost certain and the precise relationship is not known.
- **Ephrem, Commentary on the Diatessaron** 14.24 (Armenian). **Uncertain.** “Where there is one, there am I, and where there are two, there am I.” Gathercole presents this as possible influence of the presence clause.
- **Suda** (about 1000), and a later Albigensian sentence. **Uncertain.** Gathercole notes distant echoes of the Greek stone clause and of “where there is one, I am with him.” Medieval, not early citations.

---

## What this file does not do

- It drops a common gesture, topic, or single word rather than counting it as a saying parallel. Sayings 15 and 29 have no qualifying primary reference. Distinctive candidates stay, with the difference and the provenance stated.
- It does not restore Greek or Coptic, and it does not quote those languages.
- It does not rank these marks as a reconstruction score. PLAN.md §3.2 keeps evidence type and confidence separate.
- It does not feed `data/`, the mapping models, or any loader the trainer reads.
