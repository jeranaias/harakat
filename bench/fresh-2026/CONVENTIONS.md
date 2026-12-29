# How the fresh 2026 test is marked

The key is the reading a careful teacher of Modern Standard Arabic would write for the text exactly as it stands, in full.
Two people mark it independently; every disagreement is settled with a reason; the key is frozen (SHA-256) before any
system is run on the text.

1. Mark every letter that is pronounced: fatha, damma, kasra; sukun on every consonant without a vowel; shadda with its
   vowel; tanween. That includes the vowel before a long vowel (قَالَ، يَقُولُ، كَبِيرٌ) and the case ending of every word
   that takes one, also at the end of a sentence or a line (the full reading, not the pause).
2. Leave bare: ا و ي when they are the long vowel (قَالَ، يَقُولُ، فِي); the alef of the article and every joining alef
   (الْكِتَابُ، اسْتَخْدَمَ، ابْنُ، وَانْتَقَلَ); alef maqsura (عَلَى، إِلَى، مُسْتَشْفَى); the alef after tanween fath; the alef
   after the plural waw (كَتَبُوا); silent letters (مِائَةٌ، عَمْرٌو، أُولَئِكَ).
3. Article: sukun on the lam before moon letters (الْقَمَرُ، الْأَمْنُ); before sun letters the lam stays bare and the sun
   letter takes the shadda (الشَّمْسُ، النَّاسُ، الدَّوْلَةُ). Same after لِـ: لِلنَّاسِ، لِلْأَمْنِ.
4. Tanween fath sits on the letter before the final alef (كِتَابًا، جِدًّا، أَوَّلًا); on ة and on ء without an alef it sits on
   that letter (مَدِينَةً، سَمَاءً).
5. No dagger alef and no Quranic signs: هَذَا، ذَلِكَ، لَكِنَّ، اللَّهُ، الرَّحْمَنُ.
6. Never change, add, move or remove a letter, a hamza, a space, a digit or a punctuation mark. If the writer left the hamza
   off a word-initial alef that stands for a pronounced hamza (اعلن for أعلن), leave that alef bare and mark the rest.
7. Proper names and words from other languages: as they are said in Arabic news. They take their case ending (a diptote has
   no tanween and fatha for the genitive). For names from other languages and for month names, the pausal sukun is accepted
   as a second writing: أُكْتُوبَرَ/أُكْتُوبَرْ، إِيرَانَ/إِيرَانْ.
8. Two writings, separated by a slash with no spaces (form1/form2, the more standard first), only where both are standard
   readings of this word in this sentence: known variants (السَّعُودِيَّةُ/السُّعُودِيَّةُ، مِنْطَقَةٌ/مَنْطِقَةٌ،
   الدُّوَلِيُّ/الدَّوْلِيُّ، وَفْقًا/وِفْقًا، تُجَاهَ/تِجَاهَ) or grammar that allows two endings with the same meaning.
   Never use it to cover not knowing; when unsure, pick one and list the word in your notes.
9. Digits, Latin letters, punctuation, symbols: as they are.
10. One output line for every input line, in the same order. Taking the marks off an output line must give exactly the
    input line with its own marks taken off.

Formats: `key/first/`, `key/second/` hold the two markings, one file per 20 input lines (`lines-001-020.txt`, ...);
`key/notes-first.md`, `key/notes-second.md` hold each marker's doubts; `key/settled.tsv` holds every disagreement and how it
was settled; `exam/fresh-2026.txt` (first writings) and `exam/fresh-2026-any.txt` (all writings) are the frozen key.
