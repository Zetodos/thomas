# External attestations for Gospel of Thomas 31–60

Research note on ancient works outside the *Gospel of Thomas* that share, quote, or have been thought to quote sayings 31–60. This file is not the attestation catalog. The catalog is [`catalog.json`](catalog.json) and [`sayings/thomas-031.json`](sayings/thomas-031.json) through [`sayings/thomas-060.json`](sayings/thomas-060.json). Each row names the witness, the passage, and how it relates. Heading labels are identifiers only. This file is not a translation, a gloss list, or a training set. It prints no Coptic or Greek.

**Unit ids:** `thomas.31`–`thomas.60` ([id-scheme.md](../id-scheme.md)).

The typed saying files already store these distinctions. The columns below are the note’s labels, not a second schema:

| Column | Values |
| --- | --- |
| Closeness | `quotation`, `close`, `partial`, `thematic`, `distant`, `reception`, `uncertain` |
| Uncertain | `yes` or `no`. A row may be `partial` and still uncertain. `uncertain` as the only closeness mark also has Uncertain `yes`. |
| Class | `N` (New Testament or Septuagint) or `P` (other early literature). Blank when the row is kept but is not that class: later reception, a non-Greek formula, a contrast, or not a locatable early Christian attestation. |
| Checked | `checked` (read in a named edition or a pinned text), `not rechecked` (cited from scholarship; that edition was not opened here), `unchecked` (standard verse identity only; Vaticanus was not re-collated). |
| Scope | Which clause the row is about. A blank scope is the saying as a whole. |

A verbal parallel is not proof that the other book quotes Thomas. The same rule as PLAN.md §3.2 for 1 Corinthians 2:9 and saying 17. Dewey and Miller’s Q column is a modern reconstruction and is not a witness.

## What is not an external attestation

- The *Gospel of Thomas* itself. P.Oxy. 1 preserves Greek Thomas for sayings 26–33 (and material the Coptic places in saying 77). P.Oxy. 655 preserves Greek Thomas for sayings 36–39, and saying 36 is longer there than in Coptic. Those copies are not rows. Outside parallels to clauses that exist only in the Greek copy are scoped “Greek Thomas longer form, not the Coptic saying.” They do not justify printing Greek of Thomas.
- Doublets inside Thomas (39 with 102, 48 with 106, 55 with 101, 56 with 80 and 111).

## Sources checked

- Simon Gathercole, *The Gospel of Thomas: Introduction and Commentary* (Leiden: Brill, 2014), chapter 4 and logia 31–60, and his *Composition* (Cambridge, 2012) on the “world is not worthy” formula. Paraphrased.
- Arthur J. Dewey and Robert J. Miller, *The Complete Gospel Parallels* (Salem, OR: Polebridge, 2012), Thomas sections 437–456. Their English is not reproduced. They print no section for 37, 40, 42, 43, 49–53, 56, or 58–60.
- Pinned Apostolic Fathers, commit `a07f920`: 2 Clement 6.1, Ignatius to Polycarp 2.2, Ignatius to the Trallians 11.1, Polycarp to the Philippians 2.3, Didache 7.1, 7.3, and 11.7, Barnabas 9.4, Diognetus 4.2 and 4.4.
- Pinned First1KGreek Philo at `ed91552c`: *That God Is Unchangeable* 159 (`tlg0018.tlg008`); *That the Worse Attacks the Better* 62 (`tlg0018.tlg005`); *Allegorical Interpretation* book 1, section 44 (`tlg0018.tlg002`). Gathercole cites the last sentence as 1.62 under another numbering.
- Augustine, *Against an Adversary of the Law and the Prophets* 2.4.14, read in the Latin text at augustinus.it. Critical edition: Klaus-D. Daur, CCSL 49 (Turnhout: Brepols, 1985). The Brepols page was not opened.
- Clement’s carrier quotation was confirmed in M. R. James, *The Apocryphal New Testament* (Oxford, 1924), pp. 10–12, and in the standard volume reference Otto Stählin, Ludwig Früchtel, and Ursula Treu, *Clemens Alexandrinus* II, GCS 15, 2nd ed. (Berlin, 1960). The GCS page itself was not opened.
- P.Oxy. LXXXVII 5575, *The Oxyrhynchus Papyri*, vol. 87 (London: Egypt Exploration Society, 2023), pp. 6–14. No reconstruction is copied.
- Codex Sinaiticus, London, British Library, Add. MS 43725, Matthew 6:28, from T. C. Skeat, *ZNW* 37 (1938), and Dirk Jongkind, *NovT* 48 (2006), with the 2009 imaging report that the erasure is not now legible. The parchment was not reinspected.

---

## 31 — Prophet and physician (`thomas.31`)

Dewey and Miller, section 437. The prophet clause stands beside all four Gospels. The physician clause has no match.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mark | 6:4 | close | no | N | unchecked | prophet clause | A prophet is without honor in his hometown, among his relatives, and in his house. No physician clause. |
| Matthew | 13:57 | close | no | N | unchecked | prophet clause | The same prophet proverb, limited to hometown and household. |
| Luke | 4:24 | close | no | N | unchecked | prophet clause | The prophet is not acceptable in his hometown. Among the Gospels, this “acceptable” wording is the closest to the Greek Thomas form of the first clause. |
| John | 4:44 | close | no | N | unchecked | prophet clause | The narrator says a prophet has no honor in his own country. Not put on Jesus’ lips as a paired proverb. |
| Luke | 4:23 | distant | no | N | unchecked | different proverb, same scene | Jesus says the Nazareth hearers will quote “Physician, heal yourself” to him. The crowd does not speak it. It is a different physician proverb, placed immediately before 4:24. It is not “a physician does not treat those who know him.” |
| Mark | 6:5 | distant | no | N | unchecked | adjacent narration | After the prophet proverb, Mark says Jesus could do almost no deed of power there, except a few healings. Narration, not the physician aphorism. |

No ancient wording of “a physician does not treat those who know him” was found. Gathercole records Geoffrey Lloyd’s judgment to that effect.

## 32 — City on a high hill (`thomas.32`)

Dewey and Miller, section 438.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 5:14 | partial | no | N | unchecked | city that cannot be hidden | A city set on a hill cannot be hidden. Thomas adds that the city is fortified and cannot fall. Those two additions have no Matthean wording. |

A further search found no other ancient saying of a fortified city that cannot fall. 1 Enoch 9:5 says nothing is hidden from God. That is a different sentence, so it is not a row.

## 33 — Proclaim from the roofs, and the lamp (`thomas.33`)

Dewey and Miller, sections 439 and 440. In the Synoptics the two sayings are separate.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 10:27 | close | no | N | unchecked | roofs | What is heard in the ear is to be proclaimed from the roofs. Matthew also has the dark/light contrast, which this saying does not. |
| Luke | 12:3 | close | no | N | unchecked | roofs | What is said in the dark and whispered indoors will be proclaimed from the roofs. The Coptic “in the other ear” has no Lukan match; Gathercole treats that phrase as likely a copying error. |
| Matthew | 5:15 | close | no | N | unchecked | lamp | No one lights a lamp and hides it under a basket; it goes on the stand. |
| Mark | 4:21 | close | no | N | unchecked | lamp | The lamp is not put under the basket or the bed, but on the stand. |
| Luke | 8:16 | close | no | N | unchecked | lamp | Lamp, vessel or bed, then the stand, so that people who enter see the light. |
| Luke | 11:33 | close | no | N | unchecked | lamp | Lamp not in a cellar or under a basket, but on the stand. Thomas’s “hidden place” is the extra hiding clause. |
| Hippolytus | *Refutation* 5.7.28 | uncertain | yes | P | not rechecked | roofs and lamp together | Gathercole: the Naassenes set proclamation from the roofs beside not hiding a lamp. Those motifs are not adjacent in the Synoptics. Possible knowledge of the pair in Greek, not shown to be Thomas. |

## 34 — Blind guide (`thomas.34`)

Dewey and Miller, section 441.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 15:14 | close | no | N | unchecked | whole saying | If one blind person guides another, both fall into a pit. Thomas matches Matthew’s conditional shape more closely than Luke’s questions. In Matthew the guides are Pharisees. Thomas names no group. |
| Luke | 6:39 | close | no | N | unchecked | whole saying | The same picture, asked as two questions. |
| Epistula Apostolorum | 47.4 in Watson; chapter 47 in James 1924 | close | no | P | not rechecked | whole saying | A blind person leading a blind person, both falling into a pit, applied to partiality in rebuke. Mid-second century. The shared saying, not evidence that the Epistle quotes Thomas. |

### Unresolved leads

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Philo | *On the Virtues* 7 | distant | yes |  | not rechecked | bad guide and a fall | People who trust blind wealth and take a maimed guide must fall. Not “blind leading blind into a pit.” The treatise is outside the pinned First1K files (`tlg001`–`tlg008`). |
| *Testament of Reuben* | 2.9 | uncertain | yes |  | not rechecked | unresolved likeness | Gathercole mentions a possible likeness. Not confirmed as the same saying. |

## 35 — Binding the strong man (`thomas.35`)

Dewey and Miller, section 442.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mark | 3:27 | close | no | N | unchecked | whole saying | No one plunders the strong man’s house unless he first binds him. Thomas says “bind his hands,” then take from the house. |
| Matthew | 12:29 | close | no | N | unchecked | whole saying | The same sequence: enter, bind, then plunder. |
| Luke | 11:21–22 | partial | no | N | unchecked | whole saying | A strong man guards his goods until a stronger one defeats him and divides the spoil. No binding of the hands, and no “enter the house.” |
| Clement of Alexandria, *Excerpts from Theodotus* | 52.1 | partial | yes | P | not rechecked | binding the strong one | The Savior is said to tell people to bind the body as a strong man and seize its goods. Same picture, applied to the body. It does not show Theodotus knew Thomas’s “bind his hands.” |

*Gospel of Philip* 53.10–13, a soul stolen by robbers, is a different story and is not a row.

## 36 — Do not worry (`thomas.36`)

Dewey and Miller, section 443. The Coptic saying is only the command not to worry, from morning to evening and evening to morning, about what one will wear. The Greek Thomas copy, which is not an outside witness, continues with food, lilies, a garment, and lifespan. Parallels to those extra clauses are scoped separately. They are not parallels to the Coptic sentence, and they are not a reason to print Greek.

### Coptic clothing clause

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 6:25 | partial | no | N | unchecked | Coptic clothing clause | Do not worry about life, food, or drink, or about the body and clothing. The Coptic sentence keeps clothing and adds the morning/evening pair. It does not mention food. |
| Luke | 12:22 | partial | no | N | unchecked | Coptic clothing clause | Do not worry about life and food, or about the body and clothing. Same limit relative to the Coptic sentence. |

The morning-to-evening pair has no Synoptic wording.

### Greek Thomas longer form, not the Coptic saying

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 6:26 | close | no | N | unchecked | Greek Thomas longer form, not the Coptic saying | Look at the birds. Food and birds are in the Greek Thomas form’s opening, not in the Coptic clothing sentence. |
| Matthew | 6:27 | close | no | N | unchecked | Greek Thomas longer form, not the Coptic saying | Who can add to one’s lifespan. That question is in the Greek Thomas form, not in the Coptic sentence. |
| Matthew | 6:28–30 | close | no | N | unchecked | Greek Thomas longer form, not the Coptic saying | Lilies that do not toil or spin, Solomon, and the grass thrown into the oven. These are parallels to the Greek Thomas form only. |
| Matthew | 6:31–33 | close | no | N | unchecked | Greek Thomas longer form, not the Coptic saying | The Father knows what you need; seek the kingdom. In the Greek Thomas form, not in the Coptic sentence. |
| Luke | 12:24 | close | no | N | unchecked | Greek Thomas longer form, not the Coptic saying | Consider the ravens. Not in the Coptic sentence. |
| Luke | 12:25 | close | no | N | unchecked | Greek Thomas longer form, not the Coptic saying | Who can add a cubit to one’s span of life. Not in the Coptic sentence. |
| Luke | 12:27–28 | close | no | N | unchecked | Greek Thomas longer form, not the Coptic saying | Lilies and the grass in the oven. Luke has no “card.” Not in the Coptic sentence. |
| Luke | 12:29–31 | close | no | N | unchecked | Greek Thomas longer form, not the Coptic saying | Do not seek food and drink; the Father knows; seek the kingdom. Not in the Coptic sentence. |
| Justin Martyr | *1 Apology* 15 | partial | no | P | not rechecked | anxiety about food and clothing; not the morning/evening pair and not the lilies | Justin cites Jesus: do not worry about what you will eat or wear; you are better than the birds and the beasts; God feeds them; the Father knows; seek the kingdom. A citation of the shared teaching, not of Thomas, and not of the lilies. |
| P.Oxy. LXXXVII 5575, recto | *The Oxyrhynchus Papyri*, vol. 87 (2023), pp. 6–14 | uncertain | yes | P | not rechecked | editors’ reconstruction; not the Coptic clothing clause | Not a manuscript of Thomas. The 2023 edition marks preserved letters separately from editorial restorations. This catalog copies neither. On the recto, the published reconstruction places a “do not worry” about food and clothing, a “fast from the world” clause that matches saying 27, and birds. Those clauses are largely restored, not a continuous preserved sentence. The top of the recto may belong with saying 63. No morning-to-evening pair is reported. |
| P.Oxy. LXXXVII 5575, verso | *The Oxyrhynchus Papyri*, vol. 87 (2023), pp. 6–14 | uncertain | yes | P | not rechecked | Greek Thomas longer form, restored; not the Coptic saying | The verso reconstruction places lilies, Solomon, grass thrown into the oven, the Father who clothes and knows, and seeking the kingdom. Those lines are largely restored. They are not preserved continuous text, and they are not the Coptic clothing sentence. The editors allow a shared source rather than a copy of Thomas. |
| Codex Sinaiticus | London, British Library, Add. MS 43725, Matthew 6:28, scribe A, first hand | uncertain | yes | N | not rechecked | Greek Thomas longer form, not the Coptic saying | Skeat (*ZNW* 37, 1938), with ultraviolet light, reported an erased first-hand text about carding and spinning rather than growing. Jongkind (*NovT* 48, 2006) discusses it. The 2009 images show traces of an erasure and do not show recoverable letters. The variant is a reported erased reading, not letters now preserved on the page, and not a filling of a hole in Thomas. A later hand replaced it with the usual text. It does not justify printing Greek. |

## 37 — Undress without shame (`thomas.37`)

Dewey and Miller print no parallel.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gospel of the Egyptians, carried by Clement of Alexandria | *Stromateis* 3.13.92.2; the gospel is named at 3.13.93.1. Carrier edition: Stählin, Früchtel, and Treu, GCS 15, 2nd ed. (1960). Excerpt checked in James, *Apocryphal New Testament* (1924), pp. 10–12 | partial | yes | P | not rechecked | trampling clothes | Clement, arguing with Julius Cassianus, quotes the Lord: when you have trampled the garment of shame, and the two become one, and the male with the female is neither male nor female. In the next sentence Clement says this saying is not in the four Gospels handed down but in the Gospel according to the Egyptians. The trampling clause is the closest early wording to Thomas’s treading on clothes. The unity clauses also match saying 22. The excerpt has no disciples’ question, no “undress,” and no “feet.” The GCS page was not opened. Direction of dependence is uncertain. |
| Manichaean Psalm-Book | C. R. C. Allberry, *A Manichaean Psalm-Book*, Part II (Stuttgart, 1938), 278.26–30, as cited by Gathercole | reception | yes | P | not rechecked | undress and trample | A “word of Jesus” about putting off the garment of the flesh and trampling it with the feet. Gathercole judges this closer to saying 37 than the Egyptians excerpt is, because both have undressing and feet, and he still calls the case difficult. Late third century. |
| Genesis | 2:25 | thematic | no | N | unchecked | naked without shame | The man and woman were naked and not ashamed. Background only. |
| Genesis | 3:7 | thematic | no | N | unchecked | nakedness after the fall | They knew they were naked. Background only. |
| Genesis | 3:10 | thematic | no | N | unchecked | afraid because naked | Adam was afraid because he was naked. Background only. |
| *Gospel of the Savior* | 107.4–9 | uncertain | yes | P | not rechecked | disciples’ question only | The disciples ask in what form the Lord will appear. The date of that gospel is disputed. |
| *Teachings of Silvanus* | 105.13–17 | thematic | yes | P | not rechecked | stripping as metaphor | Gathercole cites stripping as leaving encumbrances. Not this dialogue. |
| *Gospel of Philip* | 66.16–20 | thematic | yes | P | not rechecked | stripping as metaphor | Gathercole cites stripping as a metaphor for the material body. Not this dialogue. |

## 38 — Desired words, then seek and not find (`thomas.38`)

Dewey and Miller, section 444. The Greek Thomas copy is too broken to compare clause by clause. The rows are to the Coptic saying.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 13:17 | partial | no | N | unchecked | first half | Many prophets and righteous people desired to see and hear what the disciples see and hear, and did not. Distant from “you desired to hear these words, and you have no one else to hear them from.” |
| Luke | 10:24 | partial | no | N | unchecked | first half | The same “many desired to see and hear and did not.” |
| John | 7:34 | partial | no | N | unchecked | second half | “You will seek me and will not find me.” Very close to the second half. |
| John | 7:36 | partial | no | N | unchecked | second half | The crowd repeats the seek-and-not-find sentence. |
| John | 8:21 | partial | no | N | unchecked | second half | You will seek me, and you will die in your sin. |
| John | 13:33 | partial | no | N | unchecked | second half | Where I am going, you cannot come. |
| Luke | 17:22 | partial | no | N | unchecked | “days are coming” frame | “Days are coming when you will desire to see … and you will not see.” The verbs are seeing, not seeking. |
| Proverbs (LXX) | 1:28 | partial | no | N | unchecked | seek and not find | They will seek wisdom and will not find her. That clause only. |
| Irenaeus | *Against Heresies* 1.20.2 | uncertain | yes | P | not rechecked | first half | A Marcosian saying Irenaeus still treats as a word of Jesus: often I desired to hear one of these words, and I had no one who might say it. In Thomas, Jesus is speaking and the hearers have no other source. Gathercole doubts influence from Thomas. |
| Epiphanius | *Panarion* 34.18.13 | uncertain | yes | P | not rechecked | first half | Repeats the Marcosian sentence in Irenaeus, *Against Heresies* 1.20.2. Same limits. |
| Cyprian | *Testimonia* 3.29, in three manuscripts | uncertain | yes | P | not rechecked | second half | A plus attributed to Baruch: a time will come when you and those after you seek me and will not find me. Gathercole leaves influence from Thomas in doubt. |
| *Acts of John* | 98 | distant | yes | P | not rechecked | first half | “One person must hear these things from me, for I need one who will hear.” Gathercole calls this more distant: the speaker needs a hearer, rather than the hearers having no other source. |

## 39 — Keys of knowledge, and serpents and doves (`thomas.39`)

Dewey and Miller, sections 445 and 446.

### Keys

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Luke | 11:52 | close | no | N | unchecked | keys | Lawyers have taken away the key of knowledge; they have not entered, and they have hindered those trying to enter. Thomas names Pharisees and scribes, uses plural “keys,” and adds that they hid them. |
| Matthew | 23:13 | partial | no | N | unchecked | not entering | Scribes and Pharisees do not enter the kingdom and block those who would enter. No keys and no “knowledge.” |
| Luke in Codex Bezae (D) | 11:52 | partial | yes | N | not rechecked | plural keys or “hidden” | Gathercole reports plural “keys” or “hidden” in D, which Thomas also has. A shared textual habit, not proof that Bezae quotes Thomas. |
| Luke in the Old Latin | 11:52 | partial | yes | N | not rechecked | plural keys or “hidden” | Gathercole groups the Old Latin (it) with Bezae for the same habit. Not rechecked. |
| Luke in the Old Syriac | 11:52, Sinaitic and Curetonian | partial | yes | N | not rechecked | plural keys or “hidden” | Gathercole cites the Sinaitic and Curetonian Syriac for the same habit. Not Greek, and not rechecked. |
| Justin Martyr | *Dialogue with Trypho* 17.4 | partial | yes | P | not rechecked | plural keys | Plural “keys,” as in Thomas and in some Syriac Luke. Not the whole saying. |
| Pseudo-Clementines | *Homilies* 18.16 | thematic | yes | P | not rechecked | “hidden” | Gathercole notes “hidden” here beside the keys saying. Not shown to quote Thomas. |
| Pseudo-Clementines | *Recognitions* 1.54 | thematic | yes | P | not rechecked | “hidden” | The same report. Not shown to quote Thomas. |
| Pseudo-Clementines | *Recognitions* 2.30 | thematic | yes | P | not rechecked | “hidden” | The same report. Not shown to quote Thomas. |
| *Shepherd of Hermas* | 72 (Similitude 8.6.5) | thematic | yes | P | not rechecked | “do not allow” | Hypocrites do not let sinners repent. That idea only. |
| *Authoritative Teaching* | 33.4–21 | thematic | yes | P | not rechecked | hindering an inquirer | People who do not seek God and hinder someone who asks about salvation. Gathercole. |
| *Apocalypse of Peter* | 78.26–31 | thematic | yes | P | not rechecked | not entering | “They will not enter, nor do they permit those who are going up.” Not the keys. Gathercole. |

### Serpents and doves

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 10:16 | close | no | N | unchecked | serpents and doves | Be shrewd as serpents and innocent as doves. Thomas has this as the command after the keys. |
| Ignatius | *To Polycarp* 2.2 | partial | no | P | checked | serpents and doves | Pinned text: be shrewd as the serpent in everything, and always innocent as the dove. Singular, addressed to Polycarp. The shared admonition, not the keys, and not a quotation of Thomas. |
| P.Oxy. LX 4009 | *The Oxyrhynchus Papyri*, vol. 60; discussed by Foster, *NTS* 52 (2006), 13–15 | partial | yes | P | not rechecked | serpents and doves | Gathercole reports this fragment beside Matthew 10:16. Some have assigned it to the *Gospel of Peter*; Foster disputes that. Not a Thomas manuscript. |

A marginal note in minuscule 1424 attributes “more than serpents” to “the Jewish gospel.” That is a variant of Matthew, not of Thomas, so it is not a row. *Song of Songs Rabbah* 2.14 §1 is a later midrash about Israel and the nations, not an early citation.

## 40 — Vine planted outside the Father (`thomas.40`)

Dewey and Miller do not print this saying. Gathercole treats Matthew 15:13 as the principal parallel.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 15:13 | close | no | N | unchecked | plant not of the Father | Every plant the heavenly Father did not plant will be uprooted. Spoken against the Pharisees. Thomas narrows “every plant” to a vine, adds that it is not established, and adds that it perishes. |
| Ignatius | *To the Trallians* 11.1 | partial | no | P | checked | “not the Father’s planting” | Pinned text: the people he warns against “are not the Father’s planting.” Early second century. Matthew’s phrase, not Thomas’s vine pulled up by the root. |
| *Gospel of Philip* | 85.29–31 | partial | yes | P | not rechecked | plant saying | Gathercole reports a citation of the Matthean plant saying. |

## 41 — To the one who has (`thomas.41`)

Dewey and Miller, section 447.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mark | 4:25 | close | no | N | unchecked | whole saying | To the one who has, more will be given; from the one who has not, even what he has will be taken. |
| Matthew | 13:12 | close | no | N | unchecked | whole saying | The same, with Matthew’s extra “and he will have abundance.” |
| Luke | 8:18 | close | no | N | unchecked | whole saying | The same, softened to “what he thinks he has.” |
| Matthew | 25:29 | close | no | N | unchecked | whole saying | The same sentence at the end of the talents. |
| Luke | 19:26 | close | no | N | unchecked | whole saying | The same sentence at the end of the pounds. |
| *Apocalypse of Peter* | 83.19–84.6 | uncertain | yes | P | not rechecked | whole saying | Gathercole lists this among further parallels of “to the one who has.” |
| Pseudo-Clementines | *Homilies* 18.16.4 | uncertain | yes | P | not rechecked | whole saying | Gathercole lists this among further parallels of the same sentence. |

Thomas adds “in his hand” and “the little which he has.” No outside match for those two phrases was found.

## 42 — Be passers-by (`thomas.42`)

No early quotation. Dewey and Miller print no parallel. It is the shortest saying in the collection.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Philo | *That God Is Unchangeable* 159 | thematic | no | P | checked | “pass by earthly things” | Pinned `tlg0018.tlg008`: those who judge it right to pass by earthly things should walk the royal road. Supports one proposed sense. Not the imperative “be passers-by,” and not attributed to Jesus. |
| *Dialogue of the Savior* | NHC III 120.25–121.1 | distant | yes | P | not rechecked | “pass by” on an ascent | “Pass by” on the way to the bridal chamber. Gathercole says the later bridge sentence is closer to this dialogue than to saying 42. |
| *Dialogue of the Savior* | NHC III 124.3 | distant | yes | P | not rechecked | “pass by” | A second “pass by” in the same dialogue. Not this command. |

### Not locatable early Christian attestations

These stay in the inventory. They are not early Christian texts of the saying, and Class is blank so they are not filed as P.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Greek and Latin epitaphs | no single inscription | distant | yes |  | unchecked | not a locatable early Christian attestation | Sellew argues that ancient readers would hear the common funerary address to the passer-by. No one inscription is cited as quoting this saying. |
| “The world is a bridge” | Petrus Alphonsi, *Disciplina clericalis* 28; Fatehpur Sikri inscription, 1601; earlier Arabic forms | reception | yes |  | not rechecked | later comparison, not an early Christian attestation | “The world is a bridge. Pass over it, but do not build your dwelling there.” Jeremias suggested a link. Gathercole treats it as a different, later sentence, closer to the *Dialogue of the Savior* than to saying 42. |

## 43 — Who are you, and the tree and its fruit (`thomas.43`)

Dewey and Miller print no parallel. The Synoptic tree sayings teach consistency. This saying charges inconsistency.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| John | 8:25 | partial | no | N | unchecked | “who are you?” | “Who are you?” Jesus answers by pointing to what he has told them from the beginning. No tree, and no “Jews.” |
| Matthew | 7:16 | thematic | no | N | unchecked | plants | Grapes are not picked from thorns, nor figs from thistles. Shared plants, opposite point. Saying 45 is the actual parallel. |
| Matthew | 7:17–20 | thematic | no | N | unchecked | tree and fruit | A tree is known by its fruit. Consistency, which this saying denies. |
| Matthew | 12:33 | thematic | no | N | unchecked | tree and fruit | Make the tree good and its fruit good. The same consistency picture. |
| Luke | 6:43 | thematic | no | N | unchecked | tree and fruit | A good tree does not bear bad fruit. |
| Luke | 6:44 | thematic | no | N | unchecked | plants | Figs are not gathered from thorns. |
| Matthew | 11:17 | thematic | no | N | unchecked | double refusal | This generation will neither dance nor mourn. Gathercole compares the shape of the charge, not the wording. |
| Luke | 7:32 | thematic | no | N | unchecked | double refusal | The same flute-and-dirge saying. |
| Matthew | 23:23 | thematic | no | N | unchecked | inconsistency | Tithe herbs and neglect justice. Not the tree image. |
| Luke | 11:42 | thematic | no | N | unchecked | inconsistency | The same woe. |
| Diognetus | 4.2 | thematic | no | P | checked | inconsistency about food | Pinned text: accepting some of God’s creatures and refusing others is called lawless. Not the tree and the fruit. |
| *Gospel of Philip* | 55.29–30 | uncertain | yes | P | not rechecked | “like the Jews” | Gathercole compares calling the apostles “Hebrews” with “you have become like the Jews.” Not the tree image. |

## 44 — Blasphemy against Father, Son, and Spirit (`thomas.44`)

Dewey and Miller, section 448.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mark | 3:28–29 | partial | no | N | unchecked | Spirit not forgiven | All sins and blasphemies will be forgiven, but blasphemy against the Holy Spirit will not. No Father/Son pair. The penalty is an eternal sin. |
| Matthew | 12:31–32 | partial | no | N | unchecked | Son of Man and Spirit | A word against the Son of Man is forgiven; a word against the Spirit is not forgiven, in this age or the next. Thomas replaces Son of Man with Son, adds the Father as also forgivable, and replaces the two ages with “on earth or in heaven.” |
| Luke | 12:10 | partial | no | N | unchecked | Son of Man and Spirit | Son of Man forgiven; Spirit not forgiven. No ages clause. |
| Didache | 11.7 | partial | no | P | checked | shared unforgivable-sin sentence | Pinned text: do not test a prophet who speaks in the Spirit, for every sin will be forgiven, but this sin will not be forgiven. The Synoptic sentence applied to prophets. No Father/Son/Spirit triad and no “earth or heaven.” |
| Manichaean *Kephalaia* | 2 Keph. 416.12–16 | reception | no | P | not rechecked | Thomas’s two changes | Gathercole: blasphemy against Father and Son is forgiven, and blasphemy against the Spirit is not, “neither on earth nor in heaven.” Those are the two changes he attributes to Thomas. Late third century. Not rechecked. |
| Manichaean *Kephalaia* | 2 Keph. 417.25–29 | reception | no | P | not rechecked | Thomas’s two changes, plus Mark | The same trinitarian form, and Gathercole notes that this passage also keeps Mark’s eternal condemnation. |
| Matthew | 28:19 | distant | no | N | unchecked | baptismal formula only | Baptism in the name of the Father, the Son, and the Holy Spirit. Shows that the order can be early. Not the blasphemy saying. |
| Didache | 7.1 | distant | no | P | checked | baptismal formula only | Pinned text. The same triad. Not the blasphemy saying. |
| Didache | 7.3 | distant | no | P | checked | baptismal formula only | Pinned text. The triad repeated for a pouring. Not the blasphemy saying. |
| Cathar excerpts | Baarda, “Vader—Zoon—Heilige Geest,” cited by Gathercole | reception | yes |  | not rechecked | later reception, not early Greek | A trinitarian form of the blasphemy saying in medieval Cathar texts. Not an early Greek witness. |
| Tuscan gospel harmony | V. Todesco, A. Vaccari, and M. Vattasso, *Il Diatessaron in volgare italiano* (Vatican City, 1938), p. 244 | reception | yes |  | not rechecked | later reception, not early Greek | Gathercole, via Baarda, notes a trinitarian form here. Medieval, and not Greek P. |

## 45 — Grapes, thorns, and the store of the heart (`thomas.45`)

Dewey and Miller, section 449.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 7:16 | close | no | N | unchecked | plants | Grapes are not picked from thorns, nor figs from thistles. |
| Matthew | 12:33 | close | no | N | unchecked | tree | Make the tree good and its fruit good, or the tree bad and its fruit bad. |
| Matthew | 12:34–35 | close | no | N | unchecked | store and speech | A good person brings good from a good store; an evil person brings evil; the mouth speaks from the heart. |
| Luke | 6:44 | close | no | N | unchecked | plants | Figs are not from thorns, nor grapes from brambles. |
| Luke | 6:45 | close | no | N | unchecked | store and speech | Good and evil stores; the mouth speaks from the heart. Thomas adds “for they do not produce fruit” and concentrates the overflow clause on wickedness. |
| James | 3:12 | partial | no | N | unchecked | plants | A fig tree does not yield olives, nor a vine figs. Same kind of impossibility, different plants. |

## 46 — None greater than John, except a child (`thomas.46`)

Dewey and Miller, section 450.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 11:11 | close | no | N | unchecked | John and the least | Among those born of women none is greater than John; yet the least in the kingdom is greater than he. |
| Luke | 7:28 | close | no | N | unchecked | John and the least | The same two-part saying. |
| Matthew | 18:3 | partial | no | N | unchecked | child | Unless you turn and become like children, you will not enter the kingdom. Thomas joins this to the John saying. |
| Mark | 10:15 | partial | no | N | unchecked | child | Whoever does not receive the kingdom as a child will not enter it. |
| Luke | 18:17 | partial | no | N | unchecked | child | The same child saying as Mark. |
| Pseudo-Macarius | *Spiritual Homilies* 28.6 | uncertain | yes | P | not rechecked | “little one” | Baker argued that Macarius also turns “the least in the kingdom” into “the little one.” Gathercole records this among the weaker Macarian parallels. |

“From Adam until John” has no outside match. The clause about John’s eyes “breaking” has none.

### Unresolved leads

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Deuteronomy | 28:65 | distant | yes | N | unchecked | proposed repair, not a witness | Gathercole’s conjecture that “eyes breaking” is a corruption of the idiom “eyes failing.” Not a parallel of this saying. |
| Lamentations | 2:11 | distant | yes | N | unchecked | proposed repair, not a witness | The same proposed repair. Not a parallel of this saying. |

## 47 — Two horses, two masters, wine, and cloth (`thomas.47`)

Dewey and Miller, sections 451 and 452. No ancient parallel of “no one can mount two horses or draw two bows” was found. A Roman *desultor* is cultural background in the commentary, not a text, so it is not a row. Thomas’s reverse wine saying and reversed patch also have no outside match.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 6:24 | close | no | N | unchecked | two masters | No one can serve two masters; he will hate one and love the other, or hold to one and despise the other. You cannot serve God and mammon. |
| Luke | 16:13 | close | no | N | unchecked | two masters | The same, with “no household servant.” Thomas has “impossible,” “honor” and “insult,” and no God/mammon sentence. |
| 2 Clement | 6.1 | close | no | P | checked | two masters | Pinned text. “The Lord says: no household servant can serve two masters,” then God and mammon. Matches Luke’s “servant” and the Synoptic application. Not Thomas’s horses, “impossible,” or “insult,” so not a quotation of Thomas. |
| Manichaean Psalm-Book | Part I, 179.24–27, as cited by Nagel and Gathercole | reception | yes | P | not rechecked | two masters | “It is impossible for a servant ever to serve two masters,” then please one and despise the other. Two contacts with Thomas against the Synoptics (the “impossible for a servant” opening, and no God/mammon), and one contact with Matthew and Luke against Thomas (“despise” rather than “insult”). Late third century. |
| Luke | 5:39 | close | no | N | unchecked | old wine | Nobody who has drunk old wine wants new at once. Only Luke has this among the Gospels. |
| Mark | 2:22 | close | no | N | unchecked | new wine, old skins | New wine is not put into old skins, or the skins burst. |
| Matthew | 9:17 | close | no | N | unchecked | new wine, old skins | The same, plus “new wine into new skins.” |
| Luke | 5:37–38 | close | no | N | unchecked | new wine, old skins | The same as Matthew. |
| Mark | 2:21 | partial | no | N | unchecked | patch; Synoptic direction | An unshrunk patch is not sewn on an old garment. Thomas reverses this: an old patch on a new garment. |
| Matthew | 9:16 | partial | no | N | unchecked | patch; Synoptic direction | The same new-patch-on-old-garment saying. |
| Luke | 5:36 | partial | no | N | unchecked | patch; Synoptic direction | A piece is not torn from a new garment to patch an old one. |

## 48 — Two at peace, and the mountain (`thomas.48`)

Dewey and Miller, section 453.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 18:19 | partial | no | N | unchecked | two agreeing | If two agree on earth about anything they ask, it will be done. Thomas’s condition is two making peace “in this one house,” not two agreeing in prayer. |
| Matthew | 21:21 | partial | no | N | unchecked | mountain | Faith can say to this mountain, “be taken up and thrown into the sea.” Thomas has “move away,” with no sea. |
| Mark | 11:23 | partial | no | N | unchecked | mountain | The same mountain-into-the-sea saying. |
| Matthew | 17:20 | partial | no | N | unchecked | mountain | Faith like a mustard seed can move a mountain. The condition is faith, not two making peace. |
| Luke | 17:6 | partial | no | N | unchecked | uprooting | Faith can uproot a mulberry tree into the sea. No mountain. |
| 1 Corinthians | 13:2 | partial | no | N | unchecked | mountain | Faith that can move mountains, in a list of gifts. No “two” and no “peace.” |
| Didascalia, Latin (Verona fragments) | 15 | partial | yes |  | not rechecked | two agree, and the mountain; Latin, not Greek P | “It is written in the Gospel: if two agree as one and say to this mountain, ‘Get up and throw yourself into the sea,’ it will happen.” It joins the two motifs. The sea clause matches Matthew, not Thomas’s “move away.” Not shown to depend on Thomas. |
| Didascalia, Syriac | 15 | distant | yes |  | not rechecked | closer to Matthew than to Thomas | Gathercole: the Syriac stays closer to Matthew than the Latin does. Not a Greek witness. |

## 49 — Solitary and elect (`thomas.49`)

Dewey and Miller print no parallel. There is no canonical beatitude with this content. Mark 10:40, Matthew 20:23, and Matthew 25:34 say the kingdom or its places were prepared. That is not “you are from it and will return to it,” so those verses are not rows.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *Dialogue of the Savior* | NHC III 120.26 | partial | yes | P | not rechecked | “elect and solitary” | The same pair of titles, in the reverse order, for those who have known the Father. Koester and Pagels claimed the dialogue knows saying 49. Gathercole says the shared language is not exact and that priority is unknown. |
| *Dialogue of the Savior* | NHC III 121.18–20 | partial | yes | P | not rechecked | “elect and solitary” | A second use of the pair in the same work. Same limits. |

## 50 — Three answers: light, children, motion and rest (`thomas.50`)

No text was found that quotes all three answers. Dewey and Miller print no parallel. Each ascent work is its own row. Passage numbers that were not fixed are in the unresolved list, not under one blank reference.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Origen | *Against Celsus* 6.31 | partial | yes | P | not rechecked | “from the light” | In the Ophite diagram, as Gathercole reports it: “I am sent pure, already part of the light of the Son and the Father.” Not the three-question script, and not “motion and rest.” |
| *First Apocalypse of James* | 33.16–18 | partial | yes | P | not rechecked | identity and origin | The reply Gathercole quotes: “I am a son, and I am from the Father.” |
| Luke | 16:8 | thematic | no | N | unchecked | title only | “Children of light.” |
| John | 12:36 | thematic | no | N | unchecked | title only | “Believe in the light, so that you may become children of light.” |
| 1 Thessalonians | 5:5 | thematic | no | N | unchecked | title only | “You are all children of light.” |
| Plato | *Parmenides* 145e | distant | yes |  | not rechecked | “motion and rest,” conceptual only | The One is both in motion and at rest. Gathercole uses this to gloss the third answer. Not a saying, and not an early Christian attestation. |

### Unresolved leads

Gathercole names these as the same kind of ascent interrogation. A page was not fixed here, so they are not given a dash in place of a reference.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *Gospel of Mary* | page not fixed in this pass | uncertain | yes | P | unchecked | ascent questions, not Thomas’s answers | Questions put to the soul by hostile powers. Not shown to quote the three answers. |
| *Gospel of Philip* quoted by Epiphanius | section not fixed in this pass | uncertain | yes | P | unchecked | ascent questions, not Thomas’s answers | Gathercole includes the Philip text Epiphanius quotes. The section was not fixed here. |
| Irenaeus | *Against Heresies*, the *apolytrosis* rite; subsection not fixed here | uncertain | yes | P | unchecked | ascent questions, not Thomas’s answers | Passwords for the ascending soul. Not shown to be Thomas’s script. |
| Epiphanius | *Panarion*, the same rite; section not fixed here | uncertain | yes | P | unchecked | ascent questions, not Thomas’s answers | Gathercole pairs him with Irenaeus. Section not fixed here. |
| *Pistis Sophia* | page not fixed in this pass | uncertain | yes | P | unchecked | ascent questions, not Thomas’s answers | Gathercole includes it in the same genre. |
| *2 Jeu* | page not fixed in this pass | uncertain | yes | P | unchecked | ascent questions, not Thomas’s answers | Gathercole includes it in the same genre. |

## 51 — The rest you seek has already come (`thomas.51`)

Dewey and Miller print no parallel. There is no Synoptic saying of “rest for the dead” and “the new world.”

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mark | 13:4 | thematic | no | N | unchecked | timing question | Disciples ask when the end will come. The question frame only. |
| Matthew | 24:3 | thematic | no | N | unchecked | timing question | The same question. |
| Luke | 21:7 | thematic | no | N | unchecked | timing question | The same question. |
| Acts | 1:6 | thematic | no | N | unchecked | timing question | “Will you at this time restore the kingdom?” Jesus redirects the question. |
| Luke | 17:20–21 | thematic | no | N | unchecked | already present | The kingdom does not come with observation; it is among you or within you. The nearest Synoptic idea to “what you seek has come, and you do not know it.” No “rest for the dead.” |
| 2 Timothy | 2:18 | thematic | no | N | unchecked | already happened | People who say the resurrection has already happened. The same debate, not this dialogue. |
| Sirach | 38:23 | distant | no | N | unchecked | formula only | “When the dead is at rest, let his remembrance rest.” A funeral sentence, not this question. |
| 2 Peter | 3:13 | thematic | no | N | unchecked | “new world” | A new heavens and a new earth. Wilson notes Bartsch’s comparison. Not “rest,” and not “it has already come.” |
| Revelation | 21:1 | thematic | no | N | unchecked | “new world” | A new heaven and a new earth. The same limit. |
| Matthew | 11:28–29 | thematic | no | N | unchecked | the word “rest” | “I will give you rest.” A different saying: an invitation to the weary. |
| *Treatise on the Resurrection* | 49.9–25 | thematic | yes | P | not rechecked | resurrection already | “Already you have the resurrection.” Meyer cites this beside saying 51. Not the disciples’ question. |
| *Gospel of Philip* | 56.15–19 | thematic | yes | P | not rechecked | resurrection before death | Gathercole: resurrection must come before death. |
| *Gospel of Philip* | 73.1–5 | thematic | yes | P | not rechecked | resurrection before death | The second passage Gathercole cites for the same point. |
| *Dialogue of the Savior* | NHC III 120, opening | thematic | yes | P | not rechecked | the word “rest” | DeConick cites the opening promise to abandon labor and stand at rest. Not this question and answer. |

## 52 — Twenty-four prophets (`thomas.52`)

The disciples assume that the prophets spoke about Jesus. Thomas’s Jesus rejects that. Luke, Acts, Romans, and John state the claim he rejects. They are contrasts, not similar teaching. Dewey and Miller print no parallel.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Luke | 24:25–27 | distant | no | N | unchecked | contrast: the claim this saying rejects | Beginning with Moses and all the prophets, Jesus interprets the things about himself. Thomas’s Jesus treats that appeal as neglecting the living one. |
| Luke | 24:44 | distant | no | N | unchecked | contrast: the claim this saying rejects | What was written in the law, the prophets, and the psalms must be fulfilled in him. The claim the saying dismisses. |
| Acts | 3:18 | distant | no | N | unchecked | contrast: the claim this saying rejects | God fulfilled what he foretold by all the prophets. |
| Acts | 3:24 | distant | no | N | unchecked | contrast: the claim this saying rejects | All the prophets from Samuel on proclaimed these days. |
| Acts | 10:43 | distant | no | N | unchecked | contrast: the claim this saying rejects | To him all the prophets bear witness. |
| Romans | 1:1–2 | distant | no | N | unchecked | contrast: the claim this saying rejects | The gospel God promised beforehand through his prophets. |
| Romans | 3:21 | distant | no | N | unchecked | contrast: the claim this saying rejects | The righteousness of God attested by the law and the prophets. |
| John | 5:39–40 | distant | no | N | unchecked | contrast: the claim this saying rejects | The scriptures testify about Jesus, and the hearers refuse to come to him. Still the claim Thomas rejects, not “you have spoken of the dead.” |
| Luke | 24:5 | partial | no | N | unchecked | living versus dead, different scene | “Why do you seek the living one among the dead?” Shares living-versus-dead. The tomb, not the prophets. |
| 4 Ezra | 14:44–47 | distant | no |  | not rechecked | background for the number only | Twenty-four books for public reading, and seventy more reserved. Explains the count. Not the dialogue, and not Greek P. |
| Josephus | *Against Apion* 1.38 | distant | no |  | not rechecked | different count, background only | Twenty-two books, not twenty-four. Not the dialogue. |
| Victorinus of Pettau | *On the Apocalypse* 4.5 | distant | no |  | not rechecked | background for the number only | Gathercole notes a count of twenty-four books here. Not the dialogue. |
| Augustine, quoting an unnamed apocryphon | *Against an Adversary of the Law and the Prophets* 2.4.14. Carrier: Augustine, about 421, quoting his adversary. Source of the saying: “some apocryphal scripture,” not named as Thomas. Read at augustinus.it, book 2, 4.14. Critical edition: Daur, CCSL 49 (1985); that page was not opened | quotation | no |  | checked | Latin citation of the dialogue, not Greek P | The apostles ask what to think of the Jewish prophets, who were thought to have sung of Christ’s coming. The reply is that they have abandoned the living one who is before them and are telling tales about the dead. Augustine rejects the quotation as from an apocryphon. He does not name Thomas. This is a Latin citation of the saying, not an early Greek P witness. |
| Pseudo-Clementines | *Recognitions* 1.59 | distant | yes | P | not rechecked | different point | DeConick compares the claim that the Law must get its authority from Christ. Gathercole says that touches the disciples’ question, not Jesus’ answer. |

## 53 — Circumcision (`thomas.53`)

Dewey and Miller print no parallel. The birth argument is not Paul’s. The later *Tanhuma* anecdote is reception, not early Greek.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Romans | 2:25–29 | partial | no | N | unchecked | circumcision in the spirit | Circumcision of the heart, in the Spirit, not in the letter. Thomas uses the idea and denies that physical circumcision is an advantage. The birth argument is not here. |
| Romans | 3:1–2 | partial | no | N | unchecked | “advantage” | Paul asks what advantage circumcision has, and answers that it has much. Thomas denies the advantage. |
| Philippians | 3:3 | thematic | no | N | unchecked | spiritual circumcision | “We are the circumcision, who worship by the Spirit.” No birth argument. |
| Colossians | 2:11 | thematic | no | N | unchecked | spiritual circumcision | A circumcision not made with hands. No birth argument. |
| Justin Martyr | *Dialogue with Trypho* 19.3 | partial | yes | P | not rechecked | natural-creation argument | “If circumcision were necessary, as you think, God would not have formed Adam uncircumcised.” The same kind of argument. Justin’s case is Adam’s creation, not children born of their mothers. |
| Barnabas | 9.4–6 | thematic | no | P | checked | fleshly circumcision rejected | Pinned text. Fleshly circumcision is abolished; the command was circumcision of the heart; other nations also circumcise. A different argument. |
| Diognetus | 4.4 | thematic | no | P | checked | ridicule | Pinned text. Boasting in mutilation of the flesh as proof of God’s choice is “worthy of mockery.” Not the birth argument. |
| Deuteronomy | 10:16 | thematic | no | N | unchecked | heart | Circumcise the foreskin of the heart. Background for “circumcision in the spirit.” |
| Jeremiah | 4:4 | thematic | no | N | unchecked | heart | Circumcise yourselves to the Lord and remove the foreskin of the heart. |
| Justin Martyr | *Dialogue with Trypho* 92.2 | thematic | yes | P | not rechecked | different argument | The patriarchs were not circumcised. Not the birth argument. |
| Cyprian | *Testimonia* 1.8 | thematic | yes | P | not rechecked | different argument | The same patriarch argument. |
| Tertullian | *Against the Jews* 2 | thematic | yes | P | not rechecked | different argument | The same patriarch argument. |
| Philo | *On the Special Laws* 1.8–10 | thematic | yes | P | not rechecked | ethical allegory | Circumcision as cutting off pleasure and pride. Outside the pinned First1K selection. Not the birth argument. |
| *Odes of Solomon* | 11.1–3 | thematic | yes | P | not rechecked | heart | Circumcision by the Most High, of the heart. Not the birth argument. |
| *Gospel of Philip* | 82.26–29 | thematic | yes | P | not rechecked | destroying the flesh | Abraham’s circumcision teaches that the flesh should be destroyed. Not the birth argument. |
| *Tanhuma* B | 7 (18a) | reception | yes |  | not rechecked | later background, not early Greek | Attributes to Q. Tineius Rufus, governor in the 130s, the question why a child does not leave the womb already circumcised. Closest wording to Thomas. The written source is a late rabbinic collection, so the second-century date of the anecdote is not secured by an early copy. Not early Greek P. |

## 54 — Blessed are the poor (`thomas.54`)

Dewey and Miller, section 454.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Luke | 6:20 | close | no | N | unchecked | whole saying | Blessed are you poor, for yours is the kingdom of God. Thomas shares “the poor” with no “in spirit,” and shares the second person “yours.” |
| Matthew | 5:3 | close | no | N | unchecked | whole saying | Blessed are the poor in spirit, for theirs is the kingdom of heaven. Thomas has no “in spirit,” uses Matthew’s “of heaven,” and uses Luke’s “yours.” |
| Polycarp | *To the Philippians* 2.3 | close | no | P | checked | poor beatitude; pronoun differs | Pinned text: “Blessed are the poor, and those persecuted for righteousness’ sake, for theirs is the kingdom of God.” “The poor,” with no “in spirit,” agrees with Luke and with Thomas against Matthew 5:3. “Kingdom of God” agrees with Luke against both Matthew and Thomas (“of heaven”). The pronoun does not: Polycarp’s third-person “theirs” differs from Luke 6:20 and from Thomas, both of which use “yours,” and it agrees with Matthew. The persecution clause is Matthew 5:10 added in. Not a quotation of Thomas. |
| James | 2:5 | partial | no | N | unchecked | poor and the kingdom | God chose the poor to be heirs of the kingdom. Not a beatitude, and not “yours is.” |

## 55 — Hate father and mother, and take up the cross (`thomas.55`)

Dewey and Miller, section 455.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Luke | 14:26 | close | no | N | unchecked | family | Whoever does not hate father and mother, and the rest of the household, even his own life, cannot be a disciple. Thomas has no wife, children, or “even his own life” in this line. |
| Luke | 14:27 | close | no | N | unchecked | cross | Whoever does not carry his own cross cannot be a disciple. Thomas adds “as I do.” |
| Matthew | 10:37 | close | no | N | unchecked | family | Whoever loves father or mother, or son or daughter, more than Jesus is not worthy of him. Thomas uses “hate” and “disciple” with Matthew’s “not worthy.” |
| Matthew | 10:38 | close | no | N | unchecked | cross | Whoever does not take the cross and follow is not worthy. |
| Mark | 8:34 | partial | no | N | unchecked | cross only | Deny yourself, take up the cross, and follow. No family sentence. |
| Matthew | 16:24 | partial | no | N | unchecked | cross only | The same cross saying. The next verse, Matthew 16:25, is about saving and losing one’s life and is not this saying. |
| Luke | 9:23 | partial | no | N | unchecked | cross only | The same cross saying, with “daily.” The next verse, Luke 9:24, is about saving and losing one’s life and is not this saying. |
| Mark | 15:21 | distant | no | N | unchecked | passion narration, not this saying | Simon of Cyrene carries the cross. Explains the image. Not the discipleship saying. |
| Matthew | 27:32 | distant | no | N | unchecked | passion narration, not this saying | The same narrative. |
| Luke | 23:26 | distant | no | N | unchecked | passion narration, not this saying | The same narrative. |
| John | 19:17 | distant | no | N | unchecked | passion narration, not this saying | Jesus carries the cross himself. Not the discipleship saying. |

## 56 — The world is a corpse (`thomas.56`)

Dewey and Miller print no parallel. The identification of the world as a corpse has no outside match. The second clause uses a shared formula.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hebrews | 11:38 | partial | no | N | unchecked | “the world is not worthy” | Of the persecuted faithful, “the world was not worthy of them.” No corpse, and no “know the world.” Gathercole, *Composition* (2012), argues that Hebrews is the earliest Christian form of an older formula and that Thomas adapts it. |
| Philo | *That the Worse Attacks the Better* 62 | distant | no | P | checked | formula only | Pinned `tlg0018.tlg005`: of the Levites, earth, water, air, heaven, and the whole world were considered an unworthy lot. The formula, with “the whole world,” and not a corpse. |
| Philo | *Allegorical Interpretation*, book 1, section 44 in the pinned text | distant | no | P | checked | formula only | Pinned `tlg0018.tlg002`: of God, the whole world would not be a worthy place. Gathercole cites this sentence as 1.62 under another numbering. About God, not a person who has found a corpse. |
| Mekhilta de-Rabbi Ishmael | Pisha 5, on Exodus 12:6 (Lauterbach) | distant | no |  | not rechecked | formula only, not Greek | R. Eliezer ha-Kappar: four virtues of which the whole world is not worthy. Third-century compilation; the rabbi is late second century. Not Greek P. |
| Mishnah | Yadayim 3.5 (Danby) | distant | no |  | not rechecked | formula only, not Greek | R. Akiba: the whole world is not worthy of the day the Song of Songs was given. Not Greek P. |
| Pseudo-Clementines | *Recognitions* 7.7 | distant | no |  | not rechecked | formula only, Latin | “Than whom the whole world is considered lesser,” said of Peter. Not Greek P, and not a corpse. |
| Proverbs (LXX) | 8:11 | distant | no | N | unchecked | proverb pattern only | Nothing desirable is worthy of wisdom. Attridge, cited by Miroshnikov, treats this as the pattern “X is not worthy of Y,” not this sentence. |
| Plato | *Timaeus* 30b | thematic | yes |  | not rechecked | world as a living body | The world is a living being with soul and mind. Miroshnikov reads saying 56 as denying that: the world is only a corpse. A philosophical contrast, not a quotation, and not an early Christian attestation. |

## 57 — Wheat and weeds (`thomas.57`)

Dewey and Miller, section 456. Mark and Luke have no form of this parable.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 13:24–30 | close | no | N | unchecked | whole parable | A man sows good seed; his enemy sows weeds by night; the servants ask to pull the weeds; he refuses, lest they uproot the wheat; at harvest the weeds are burned and the wheat is gathered. Thomas keeps that plot and drops the sprouting, the servants’ question, and the gathering of the wheat. On the commentary’s report of Meier, the weed-name is otherwise almost unused before this parable and in the New Testament occurs only in Matthew. |
| Clement of Alexandria, *Excerpts from Theodotus* | 53.1 | thematic | yes | P | not rechecked | later allegory, not a quotation of Thomas | Weeds among wheat read as soul mixed with matter. Gathercole. |
| Epiphanius | *Panarion* 66.65 | thematic | yes | P | not rechecked | later allegory, not a quotation of Thomas | The same allegory, attributed to the Manichaeans. Gathercole. |

## 58 — The one who has laboured and found life (`thomas.58`)

No close shared saying. Dewey and Miller print no parallel. The verb can be read as “laboured” or “suffered.”

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matthew | 5:10 | partial | yes | N | unchecked | suffering beatitude | Blessed are those persecuted for righteousness. Assumes the “suffered” reading. No “found life.” |
| Matthew | 5:11 | partial | yes | N | unchecked | suffering beatitude | Blessed are you when people revile you. Same limit. |
| Luke | 6:22 | partial | yes | N | unchecked | suffering beatitude | Blessed are you when people hate you. Same limit. |
| 1 Peter | 3:14 | partial | yes | N | unchecked | suffering beatitude | If you suffer for righteousness, you are blessed. Gathercole. Assumes the “suffered” reading. |
| James | 1:12 | partial | yes | N | unchecked | endurance and life | Blessed is the one who endures trial; he will receive the crown of life. “Life” is the extra contact. Gathercole says this is no closer than the Sermon beatitudes. |
| Matthew | 11:28–30 | thematic | no | N | unchecked | labor and rest | Come to me and I will give you rest. Grant and Freedman treat “find life” here as the pair of “find rest” in saying 90. A different saying. |
| Proverbs | 8:34–36 | thematic | no | N | unchecked | finding life | Happy is the one who watches at wisdom’s doors; the one who finds wisdom finds life. Meyer. Not a beatitude of someone who has already labored. |
| Sirach | 51:26–27 | thematic | no | N | unchecked | labor | Put on wisdom’s yoke and labor a little, and you will find rest. Meyer. Rest rather than life. |
| Crates | *Epistles* 15 | thematic | yes |  | not rechecked | philosophical comparison, not an early Christian citation | Meyer: the Cynic works hard at philosophy. Not a Jesus saying. |
| Crates | *Epistles* 16 | thematic | yes |  | not rechecked | philosophical comparison, not an early Christian citation | The second letter Meyer cites for the same point. |

## 59 — Look at the living one while you are alive (`thomas.59`)

Dewey and Miller print no parallel. No Synoptic sentence of this warning was found.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Isaiah | 55:6 | thematic | no | N | unchecked | urgency only | Seek the Lord while he may be found. No “living one,” and no postmortem failure to see. |
| John | 7:34 | partial | no | N | unchecked | seek and not find | “You will seek me and will not find me.” Closer to saying 38 than to “while you are alive.” |
| John | 8:21 | partial | no | N | unchecked | seek and not find | You will seek me, and you will die in your sin. |
| John | 13:33 | partial | no | N | unchecked | cannot come | Where I am going, you cannot come. |
| John | 12:35 | thematic | no | N | unchecked | while you still can | Walk while you have the light, before darkness overtakes you. Urgency during the present life. No “living one.” |

## 60 — A Samaritan carrying a lamb (`thomas.60`)

Dewey and Miller print no parallel. Gathercole calls the saying textually damaged at the start. A second search did not find a shared parable or a quotation of this scene.

| Witness | Reference | Closeness | Uncertain | Class | Checked | Scope | How it relates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Luke | 10:30–35 | distant | yes | N | unchecked | different story, not a parallel of the lamb scene | A different Samaritan story. The traveller goes down from Jerusalem to Jericho, not “into Judaea” with a lamb, and the point is mercy, not a corpse that can be eaten. A shared kind of character is not a parallel of this scene. The row is kept so the comparison is not lost. |
| *Gospel of Philip* | 73.19–22 | thematic | yes | P | not rechecked | corpse that is eaten | Gathercole reports: “this world is a corpse-eater.” Matches the application, not the Samaritan scene. Direction unknown. |
| Heracleon | fragment 12, on John 2:13 | uncertain | yes | P | not rechecked | unresolved similarity | Gathercole notes similarities and judges them probably coincidental. Kept so the lead is not dropped. |

---

## How to read the range

Every saying in 31–60 has at least one row. Closeness, Uncertain, Class, and Scope are separate, so a later file can keep them apart.

Clear shared lines, parables, or beatitudes, sometimes reshaped: 31 (prophet clause), 32, 33, 34, 35, 36 (Coptic clothing clause only in part), 39, 40, 41, 44, 45, 46, 47 (not the horses, the reverse wine, or the reversed patch), 48, 54, 55, 57.

Saying 36’s lilies, birds, and lifespan rows, and the P.Oxy. 5575 and Sinaiticus rows, belong to the Greek Thomas longer form or to an editorial reconstruction. They are not parallels to the Coptic clothing sentence.

Saying 37’s garment-of-shame line is carried by Clement and sourced to the Gospel of the Egyptians. Saying 52’s dialogue is a Latin quotation in Augustine of an unnamed apocryphon. Neither is filed as early Greek P.

Saying 52’s Luke, Acts, Romans, and John rows are contrasts: they state the claim the saying rejects.

Saying 42’s epitaphs and bridge sentence, saying 44’s Cathar and Tuscan rows, and saying 53’s *Tanhuma* row are not early Greek P. Unresolved leads that still lack a fixed page are listed under that heading and were not given a blank reference.
