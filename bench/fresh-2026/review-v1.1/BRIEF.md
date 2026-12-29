# Checking an answer key for Arabic vowel marks

An answer key gives the full vowel marking (tashkeel) of Modern Standard Arabic text written in 2026. Automatic systems
marked the same text. Each item below is one word where a system's marking is not one of the writings the key accepts.
Your job is to decide, for each item, whether the system's writing is ALSO a correct reading, and whether the key itself
is wrong. You are not told which system wrote what, and it does not matter: judge the Arabic.

## What you get

Your items file has one item per line, tab-separated:

- `id`: the item number (D0001, ...).
- `kind`: `inside` (the difference is inside the word) or `ending` (only the last letter differs, mostly case or mood).
- `key (accepted writings)`: the writings the key accepts, separated by ` / ` when there is more than one.
- `proposed`: the system's writing.
- `where they differ`: the letters that count as different, compared with the closest accepted writing: position from the
  start of the word, the letter, the key's marks and the proposed marks. Only these letters matter.
- `sentence`: the unmarked sentence, with the word in ⟦ ⟧.

How differences are counted, so you know what you are looking at:

- A letter the key leaves bare is not judged, whatever the system puts on it.
- Sukun and no mark count as the same thing: where the key has sukun, the proposal may have sukun or nothing. Where the
  key has a vowel, sukun or nothing in the proposal is a difference.
- A word that appears several times with the same key writing and the same proposal inside the word is one item.

## How the key is written

1. Every pronounced letter is marked: fatha, damma, kasra; sukun on a consonant without a vowel; shadda with its vowel;
   tanween. The case ending of every word that takes one is written, also at the end of a sentence (the full reading,
   not the pause).
2. Bare: ا و ي when they are the long vowel; the alef of the article and every joining alef (hamzat al-wasl); alef
   maqsura; the alef after tanween fath; the alef after the plural waw; silent letters.
3. Article: sukun on the lam before moon letters; before sun letters the lam stays bare and the sun letter takes shadda.
   Before a joining alef the lam of the article takes kasra (الِاسْتِقْلَالُ).
4. Tanween fath sits on the letter before the final alef (كِتَابًا); on ة and on ء without an alef it sits on that letter.
5. No dagger alef and no Quranic signs: هَذَا، ذَلِكَ، لَكِنَّ، اللَّهُ.
6. Letters, hamzas, spaces, digits and punctuation are exactly as the writer typed them. If the writer left a hamza off,
   that alef stays bare and the rest is marked.
7. Proper names and foreign words are marked as they are said in Arabic news. They take their case ending (a diptote has
   no tanween and takes fatha for the genitive). For foreign names, foreign country and city names, and month names, the
   pausal sukun on the last letter is accepted as a second writing. Arabic names, including Arabic place names, take
   their case ending only.
8. In a foreign name, a vowel that cannot be known is left bare, and so is the first consonant of a cluster at the start
   of a word. In a name of several words, the inner words leave their last letter bare.
9. Two month names joined by a slash in one token (أغسطس/آب) are one word whose endings are left bare.
10. Where the correct ending would need a letter the writer did not type (for example the alef of tanween fath after a
    number), the ending is left bare. Words with a typing error or two words run together are left bare where a mark
    would need a letter change.
11. Two writings are accepted only where both are standard readings of this word in this sentence: known variants
    (السَّعُودِيَّةُ/السُّعُودِيَّةُ، وَفْقًا/وِفْقًا) or grammar that allows two endings with the same meaning (parenthetical
    words, titles, lists, an attachment that can go two ways).

## What to answer

For every item, one line in your output file, tab-separated, in the same order as your items file:

    id <TAB> verdict <TAB> key_wrong <TAB> reason

- `verdict`:
  - `yes`: the proposed writing is a correct, standard reading of this word in this sentence: a variant in common
    educated use or listed in a major dictionary; a case ending or mood the grammar of this sentence allows with the
    same meaning; or an equally plausible reading of the sentence. Say yes only if a careful teacher of Modern Standard
    Arabic would accept it in a fully marked text.
  - `no`: the proposed writing is wrong here: wrong case or mood for this sentence, a form that does not exist, a
    colloquial form, a different word that does not fit, a pausal ending on an ordinary word, or anything else a careful
    teacher would correct.
  - `unsure`: you cannot decide.
- `key_wrong`: `yes` if the key's writing (all of its accepted writings) is wrong in this sentence, otherwise `no`.
- `reason`: required when verdict is yes or unsure, or key_wrong is yes: a short English reason, with the correct form if
  the key is wrong (for example `variant: both khidma plurals in use` or `key wrong: subject of kana, must be nominative
  -> ...`). For a plain no, a few words are enough.

Work from your own knowledge of Arabic; do not search the web, and read no file other than this brief and your items
file. Be strict and consistent: the same question should get the same answer every time it comes up. Write your output
file as you go, at least every 50 items, so nothing is lost if you are interrupted.
