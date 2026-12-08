"""The assistant's vocabulary: moods, things a viewer may want to avoid, genres and languages."""
from __future__ import annotations

from dataclasses import dataclass, field

GENRES = (
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family", "Fantasy",
    "History", "Horror", "Music", "Mystery", "Romance", "Science Fiction", "Thriller", "War", "Western",
)


@dataclass(frozen=True)
class Mood:
    label: str
    emoji: str
    description: str  # embedded and compared with each movie, so write it like a plot blurb
    boost_genres: tuple[str, ...]
    triggers: tuple[str, ...]
    avoid_if_negated: str | None = None  # "not sad" -> avoid "sad_ending"


MOODS: dict[str, Mood] = {
    "feel_good": Mood(
        "Feel-good", "😊",
        "A warm, uplifting, feel-good story with humour, friendship, hope and a happy ending.",
        ("Comedy", "Family", "Animation", "Romance", "Music", "Adventure"),
        ("feel good", "feel-good", "feelgood", "happy", "uplifting", "cheerful", "light-hearted",
         "lighthearted", "positive", "heartwarming", "wholesome"),
    ),
    "romantic": Mood(
        "Romantic", "💕",
        "A romantic love story about two people falling in love, full of chemistry and emotion.",
        ("Romance",),
        ("romantic", "love story", "date night", "couple", "couples", "valentine"),
    ),
    "thrilling": Mood(
        "Thrilling", "😰",
        "A tense, edge-of-your-seat story full of suspense, danger and a race against time.",
        ("Thriller", "Action", "Crime", "Mystery"),
        ("thrilling", "suspense", "suspenseful", "edge of", "gripping", "nail-biting", "nail biting",
         "intense", "tense"),
    ),
    "mind_bending": Mood(
        "Mind-bending", "🌀",
        "A clever mind-bending story with twists, puzzles, hidden truths and shifting reality.",
        ("Mystery", "Science Fiction", "Thriller"),
        ("mind-bending", "mind bending", "mindbending", "twist", "twists", "twisty", "plot twist",
         "confusing", "puzzle"),
    ),
    "emotional": Mood(
        "Emotional", "🥹",
        "A deeply moving emotional drama about family, relationships and human connection.",
        ("Drama",),
        ("emotional", "touching", "moving", "heartfelt", "meaningful"),
    ),
    "sad": Mood(
        "Sad / tearjerker", "😢",
        "A sad, tearjerking drama about loss and heartbreak that will make you cry.",
        ("Drama", "Romance"),
        ("sad", "cry", "crying", "tearjerker", "tear-jerker", "heartbreaking", "tragic", "depressing"),
        avoid_if_negated="sad_ending",
    ),
    "funny": Mood(
        "Funny", "😂",
        "A hilarious light-hearted comedy that is easy to watch and makes you laugh out loud.",
        ("Comedy",),
        ("funny", "laugh", "laughs", "hilarious", "humor", "humour", "comic"),
    ),
    "inspiring": Mood(
        "Inspiring", "💪",
        "An inspiring story of perseverance, underdogs and people chasing their dreams against the odds.",
        ("Drama", "Music", "History"),
        ("inspiring", "inspirational", "motivational", "motivating", "underdog"),
    ),
    "adventurous": Mood(
        "Adventurous", "🗺️",
        "A big epic adventure with a quest, exploration, spectacle and a journey across the world.",
        ("Adventure", "Fantasy", "Action", "Science Fiction"),
        ("adventure", "adventurous", "epic", "quest"),
    ),
    "scary": Mood(
        "Scary", "👻",
        "A frightening story full of dread, fear and supernatural terror.",
        ("Horror",),
        ("scary", "spooky", "creepy", "frightening", "terrifying"),
        avoid_if_negated="scary",
    ),
    "dark": Mood(
        "Dark & gritty", "🌑",
        "A dark, gritty, serious story of crime, moral conflict and obsession.",
        ("Crime", "Thriller", "Drama"),
        ("dark", "gritty", "noir", "disturbing", "bleak"),
    ),
    "family": Mood(
        "Family night", "👨‍👩‍👧",
        "A wholesome family-friendly movie that children and adults can enjoy together.",
        ("Family", "Animation"),
        ("family-friendly", "family friendly", "for kids", "kids", "children", "kid-friendly", "all ages"),
    ),
}


@dataclass(frozen=True)
class Avoid:
    label: str
    triggers: tuple[str, ...]  # only count when negated ("no violence", "without gore")
    words: tuple[str, ...]  # appear in plots/keywords of movies that tend to have this
    risk_genres: dict[str, float] = field(default_factory=dict)
    text: str = ""  # embedded; movies close to it get penalised
    lenient_genres: tuple[str, ...] = ()  # lexical hits count less in these genres


AVOID: dict[str, Avoid] = {
    "sad_ending": Avoid(
        "a sad or tragic ending",
        ("sad", "tragic", "tragedy", "depressing", "heartbreaking", "heartbreak", "tearjerker", "tear-jerker",
         "downer", "miserable", "unhappy ending", "bad ending", "sad ending", "cry", "crying"),
        ("tragedy", "tragic", "grief", "grieving", "death", "dies", "dying", "suicide", "terminal", "cancer",
         "loss", "heartbreak", "heartbreaking", "funeral", "mourning", "widow", "holocaust", "massacre",
         "murder", "killed", "sacrifice", "disease", "illness", "separated", "doomed"),
        {"War": 0.2, "History": 0.1, "Drama": 0.1},
        "A tragic, heartbreaking story with a sad ending, death, grief and loss.",
        ("Comedy", "Family", "Animation"),
    ),
    "violence": Avoid(
        "graphic violence",
        ("violent", "violence", "gore", "gory", "bloody", "brutal", "graphic"),
        ("violence", "violent", "gore", "massacre", "brutal", "torture", "murder", "killer", "revenge",
         "assassin", "gangster", "war", "serial"),
        {"Horror": 0.4, "War": 0.4, "Crime": 0.25, "Action": 0.1},
        "Brutal graphic violence, killing, gore and bloodshed.",
    ),
    "scary": Avoid(
        "scary or horror content",
        ("scary", "horror", "spooky", "creepy", "jump scares", "frightening", "terrifying"),
        ("horror", "haunted", "demon", "possession", "ghost", "monster", "slasher", "supernatural"),
        {"Horror": 1.0, "Thriller": 0.15},
        "A frightening horror story with ghosts, monsters and terror.",
    ),
}

# Said in the positive but meaning "avoid sad endings"
HAPPY_ENDING_PHRASES = (
    "happy ending", "good ending", "hopeful ending", "positive ending", "feel good ending", "feel-good ending",
)

GENRE_WORDS: dict[str, tuple[str, ...]] = {
    "action": ("Action",), "adventure": ("Adventure",), "animation": ("Animation",), "animated": ("Animation",),
    "cartoon": ("Animation",), "anime": ("Animation",), "comedy": ("Comedy",), "comedies": ("Comedy",),
    "crime": ("Crime",), "gangster": ("Crime",), "documentary": ("Documentary",), "documentaries": ("Documentary",),
    "drama": ("Drama",), "family": ("Family",), "fantasy": ("Fantasy",), "history": ("History",),
    "historical": ("History",), "horror": ("Horror",), "music": ("Music",), "musical": ("Music",),
    "mystery": ("Mystery",), "romance": ("Romance",), "romantic": ("Romance",),
    "rom-com": ("Romance", "Comedy"), "romcom": ("Romance", "Comedy"), "sci-fi": ("Science Fiction",),
    "scifi": ("Science Fiction",), "sci fi": ("Science Fiction",), "science fiction": ("Science Fiction",),
    "thriller": ("Thriller",), "thrillers": ("Thriller",), "war": ("War",), "western": ("Western",),
}

LANGUAGE_WORDS: dict[str, tuple[str, ...]] = {
    "bollywood": ("hi",), "hindi": ("hi",), "hollywood": ("en",), "english": ("en",), "korean": ("ko",),
    "japanese": ("ja",), "anime": ("ja",), "tamil": ("ta",), "telugu": ("te",), "malayalam": ("ml",),
    "kannada": ("kn",), "bengali": ("bn",), "marathi": ("mr",), "punjabi": ("pa",), "french": ("fr",),
    "spanish": ("es",), "german": ("de",), "chinese": ("zh",), "italian": ("it",),
    "south indian": ("ta", "te", "ml", "kn"), "indian": ("hi", "ta", "te", "ml", "kn", "bn", "mr", "pa"),
}

LANGUAGE_NAMES = {
    "en": "English (Hollywood)", "hi": "Hindi (Bollywood)", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam",
    "kn": "Kannada", "bn": "Bengali", "mr": "Marathi", "pa": "Punjabi", "ko": "Korean", "ja": "Japanese",
    "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "zh": "Chinese", "cn": "Cantonese",
    "th": "Thai", "tr": "Turkish", "ru": "Russian", "pt": "Portuguese",
}
