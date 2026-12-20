"""Deterministic in-code corpora for the stub environments.

Kept small enough to inline (avoiding package-data complexity) but large
enough that benchmarks run against them produce non-degenerate results.
Every stub env imports from here.

~100 rest-corpus entries, ~30 canned shell commands, ~80 vector-index
documents. All are plausible, in-domain content for their respective
stubs.
"""

from __future__ import annotations

# ---- StubRestAPI: 100 travel-and-science articles ----
_REST_CAPITALS: tuple[dict[str, str], ...] = tuple(
    {"title": f"{city} travel guide", "snippet": f"{city} is the capital of {country}."}
    for city, country in (
        ("Paris", "France"),
        ("Berlin", "Germany"),
        ("Madrid", "Spain"),
        ("Rome", "Italy"),
        ("Lisbon", "Portugal"),
        ("Amsterdam", "Netherlands"),
        ("Vienna", "Austria"),
        ("Prague", "Czech Republic"),
        ("Warsaw", "Poland"),
        ("Budapest", "Hungary"),
        ("Stockholm", "Sweden"),
        ("Oslo", "Norway"),
        ("Helsinki", "Finland"),
        ("Copenhagen", "Denmark"),
        ("Dublin", "Ireland"),
        ("Brussels", "Belgium"),
        ("Zagreb", "Croatia"),
        ("Athens", "Greece"),
        ("Bucharest", "Romania"),
        ("Sofia", "Bulgaria"),
        ("Tokyo", "Japan"),
        ("Seoul", "South Korea"),
        ("Beijing", "China"),
        ("Bangkok", "Thailand"),
        ("Hanoi", "Vietnam"),
        ("Manila", "Philippines"),
        ("Jakarta", "Indonesia"),
        ("Singapore", "Singapore"),
        ("Kuala Lumpur", "Malaysia"),
        ("Delhi", "India"),
        ("Islamabad", "Pakistan"),
        ("Kathmandu", "Nepal"),
        ("Colombo", "Sri Lanka"),
        ("Tehran", "Iran"),
        ("Riyadh", "Saudi Arabia"),
        ("Cairo", "Egypt"),
        ("Nairobi", "Kenya"),
        ("Addis Ababa", "Ethiopia"),
        ("Pretoria", "South Africa"),
        ("Accra", "Ghana"),
        ("Dakar", "Senegal"),
        ("Abuja", "Nigeria"),
        ("Rabat", "Morocco"),
        ("Tunis", "Tunisia"),
        ("Algiers", "Algeria"),
        ("Ottawa", "Canada"),
        ("Mexico City", "Mexico"),
        ("Washington", "United States"),
        ("Havana", "Cuba"),
        ("San Jose", "Costa Rica"),
        ("Brasilia", "Brazil"),
        ("Buenos Aires", "Argentina"),
        ("Santiago", "Chile"),
        ("Lima", "Peru"),
        ("Bogota", "Colombia"),
        ("Caracas", "Venezuela"),
        ("Quito", "Ecuador"),
        ("Montevideo", "Uruguay"),
        ("Asuncion", "Paraguay"),
        ("La Paz", "Bolivia"),
        ("Canberra", "Australia"),
        ("Wellington", "New Zealand"),
        ("Suva", "Fiji"),
        ("Honiara", "Solomon Islands"),
        ("Port Moresby", "Papua New Guinea"),
    )
)

_REST_SCIENCE: tuple[dict[str, str], ...] = (
    {
        "title": "Photosynthesis basics",
        "snippet": "Photosynthesis converts light into chemical energy in plants.",
    },
    {
        "title": "Mitochondria function",
        "snippet": "Mitochondria are the primary energy-producing organelles in eukaryotic cells.",
    },
    {
        "title": "The water cycle",
        "snippet": "Evaporation, condensation, and precipitation move water through the atmosphere.",
    },
    {
        "title": "Plate tectonics",
        "snippet": "Earth's lithosphere is divided into plates that move over the mantle.",
    },
    {
        "title": "Deep sea anglerfish",
        "snippet": "Anglerfish use bioluminescent lures to attract prey in the deep sea.",
    },
    {
        "title": "Elephants of Africa",
        "snippet": "African elephants are the largest living terrestrial animals.",
    },
    {
        "title": "The theory of relativity",
        "snippet": "Einstein's special relativity relates space, time, and the speed of light.",
    },
    {
        "title": "Black hole formation",
        "snippet": "Black holes form from the collapse of massive stars after supernova.",
    },
    {
        "title": "Volcano types",
        "snippet": "Shield, stratovolcano, and cinder cone describe different volcano shapes.",
    },
    {
        "title": "The human genome",
        "snippet": "The human genome contains approximately 3 billion base pairs across 23 chromosomes.",
    },
    {
        "title": "Coral reef ecosystems",
        "snippet": "Coral reefs support about a quarter of marine species despite covering less than one percent of the ocean.",
    },
    {
        "title": "Arctic sea ice",
        "snippet": "Arctic sea ice forms seasonally and is a key indicator of climate change.",
    },
    {
        "title": "Antibiotic resistance",
        "snippet": "Overuse of antibiotics drives resistance in bacterial populations.",
    },
    {
        "title": "CRISPR gene editing",
        "snippet": "CRISPR enables targeted modification of DNA sequences in many organisms.",
    },
    {
        "title": "Honeybee communication",
        "snippet": "Honeybees use a waggle dance to communicate the location of food sources.",
    },
    {
        "title": "The Kuiper belt",
        "snippet": "The Kuiper belt is a ring of icy bodies beyond Neptune, home to Pluto and others.",
    },
    {
        "title": "Permafrost thawing",
        "snippet": "Permafrost stores large amounts of organic carbon; thawing releases greenhouse gases.",
    },
    {
        "title": "The water bear",
        "snippet": "Tardigrades, or water bears, survive extreme temperatures and radiation in cryptobiosis.",
    },
    {
        "title": "Great Barrier Reef",
        "snippet": "The Great Barrier Reef off Australia is the world's largest coral reef system.",
    },
    {
        "title": "Photon wave-particle duality",
        "snippet": "Photons exhibit both wave and particle behavior in different experiments.",
    },
    {
        "title": "The Krebs cycle",
        "snippet": "The Krebs cycle produces ATP in the mitochondria during cellular respiration.",
    },
    {
        "title": "Dark matter",
        "snippet": "Dark matter does not emit light but exerts gravitational effects on galaxies.",
    },
    {
        "title": "Quantum entanglement",
        "snippet": "Entangled quantum systems show correlated states across arbitrary distances.",
    },
    {
        "title": "The Higgs boson",
        "snippet": "The Higgs boson was observed at CERN in 2012, completing the Standard Model.",
    },
    {
        "title": "Cambrian explosion",
        "snippet": "Most major animal phyla appear in the fossil record during the Cambrian period.",
    },
    {
        "title": "Supercontinent Pangaea",
        "snippet": "Pangaea was a supercontinent that broke apart beginning around 175 million years ago.",
    },
    {
        "title": "The Atlantic conveyor",
        "snippet": "The Atlantic Meridional Overturning Circulation moves heat from the tropics to the north.",
    },
    {
        "title": "Pacific Ring of Fire",
        "snippet": "The Pacific Ring of Fire hosts the majority of Earth's active volcanoes and earthquakes.",
    },
    {
        "title": "Glacier retreat",
        "snippet": "Global glacier mass has been declining steadily since the mid-twentieth century.",
    },
    {
        "title": "Ocean acidification",
        "snippet": "Ocean acidification results from increased atmospheric carbon dioxide dissolving in seawater.",
    },
    {
        "title": "The giant panda",
        "snippet": "The giant panda is endemic to south-central China and feeds almost exclusively on bamboo.",
    },
    {
        "title": "Amazon rainforest",
        "snippet": "The Amazon rainforest hosts around ten percent of known species on Earth.",
    },
    {
        "title": "The Sahara desert",
        "snippet": "The Sahara is the largest hot desert in the world, covering much of North Africa.",
    },
    {
        "title": "Himalayan geology",
        "snippet": "The Himalayas formed from the collision of the Indian and Eurasian plates.",
    },
    {
        "title": "Chernobyl exclusion zone",
        "snippet": "The Chernobyl exclusion zone has become a de facto wildlife reserve since 1986.",
    },
)

REST_CORPUS: tuple[dict[str, str], ...] = _REST_CAPITALS + _REST_SCIENCE

REST_DISTRACTORS: tuple[dict[str, str], ...] = (
    {
        "title": "Random recipe one",
        "snippet": "Combine flour, water, and yeast; let rest overnight.",
    },
    {
        "title": "Random recipe two",
        "snippet": "Toast cumin seeds, grind them, add to the curry base.",
    },
    {
        "title": "Random recipe three",
        "snippet": "Whisk eggs with sugar, fold in flour, bake twenty minutes.",
    },
    {
        "title": "Chess opening",
        "snippet": "The Sicilian defense begins with pawn to c5 against e4.",
    },
    {
        "title": "Guitar maintenance",
        "snippet": "Loosen strings before replacing them to avoid stressing the neck.",
    },
    {
        "title": "Bicycle gear ratio",
        "snippet": "Higher gear ratios require more force per pedal stroke.",
    },
    {
        "title": "Knitting cast on",
        "snippet": "The long-tail cast on is a common starting method for knitting.",
    },
    {
        "title": "Woodworking joint",
        "snippet": "A dovetail joint is strong in tension and used in drawer fronts.",
    },
)


# ---- StubShell: canned command outputs ----
_LS_LONG = "\n".join(
    [
        "drwxr-xr-x 2 agent agent 4096 Jan 15 09:00 docs",
        "-rw-r--r-- 1 agent agent  512 Jan 15 09:05 notes.txt",
        "-rw-r--r-- 1 agent agent 2048 Jan 15 09:10 data.csv",
        "-rwxr-xr-x 1 agent agent 8192 Jan 15 09:12 script.sh",
    ]
)

SHELL_CANNED: dict[str, str] = {
    "ls": "file_a.txt\nfile_b.txt\n",
    "ls -la": _LS_LONG,
    "ls docs": "chapter_1.md\nchapter_2.md\nindex.md\n",
    "pwd": "/sandbox\n",
    "whoami": "agent\n",
    "date": "Mon Jan 15 09:00:00 UTC 2026\n",
    "echo hi": "hi\n",
    "echo hello world": "hello world\n",
    "wc -l notes.txt": "24 notes.txt\n",
    "head notes.txt": "First line of notes\nSecond line\nThird line\n",
    "python --version": "Python 3.12.0\n",
    "git status": "On branch main\nnothing to commit, working tree clean\n",
    "env | head": "PATH=/usr/bin\nHOME=/sandbox\nUSER=agent\n",
    "df -h .": "Filesystem      Size  Used Avail Use% Mounted on\n/dev/sda1        40G   12G   26G  32% /sandbox\n",
}


# ---- StubVectorStore: 80 documents across three topics ----
VECTOR_INDEX: tuple[dict[str, str], ...] = tuple(
    {"doc_id": f"d{i:03d}", "text": text}
    for i, text in enumerate(
        (
            # Geography (0-29)
            "The capital of France is Paris.",
            "The capital of Germany is Berlin.",
            "The capital of Spain is Madrid.",
            "The capital of Italy is Rome.",
            "The capital of Portugal is Lisbon.",
            "The capital of Japan is Tokyo.",
            "The capital of South Korea is Seoul.",
            "The capital of China is Beijing.",
            "The capital of Thailand is Bangkok.",
            "The capital of India is New Delhi.",
            "The capital of Brazil is Brasilia.",
            "The capital of Argentina is Buenos Aires.",
            "The capital of Peru is Lima.",
            "The capital of Chile is Santiago.",
            "The capital of Canada is Ottawa.",
            "The capital of Mexico is Mexico City.",
            "Paris is located on the River Seine in northern France.",
            "Berlin sits on the River Spree in eastern Germany.",
            "The Alps run through Austria, Switzerland, France, and Italy.",
            "The Amazon rainforest spans nine countries in South America.",
            "The Sahara desert covers much of North Africa.",
            "Mount Everest lies on the border of Nepal and China.",
            "The Great Barrier Reef is off the coast of Queensland, Australia.",
            "Antarctica has no permanent human population outside research stations.",
            "The Panama Canal connects the Atlantic and Pacific Oceans.",
            "The Nile River flows through eleven countries in Africa.",
            "The Rhine flows from the Alps through Germany to the Netherlands.",
            "Yellowstone is an active supervolcano in the western United States.",
            "The Dead Sea has the lowest land elevation on Earth.",
            "The Mariana Trench is the deepest point in Earth's oceans.",
            # Biology (30-59)
            "Photosynthesis converts light energy into chemical energy.",
            "Mitochondria are the powerhouses of eukaryotic cells.",
            "DNA carries the genetic instructions for all known living organisms.",
            "Proteins are long chains of amino acids folded into specific shapes.",
            "The human body contains approximately 37 trillion cells.",
            "Honeybees communicate the location of food through a waggle dance.",
            "Octopuses have three hearts and distributed neural tissue.",
            "Trees communicate through underground networks of mycorrhizal fungi.",
            "Antibiotic resistance evolves when bacteria survive incomplete treatment.",
            "The human genome contains about three billion base pairs of DNA.",
            "Viruses are not generally classified as living organisms.",
            "Red blood cells lack nuclei to maximize oxygen-carrying capacity.",
            "The blue whale is the largest animal known to have ever existed.",
            "Tardigrades can survive vacuum, radiation, and extreme temperatures.",
            "CRISPR-Cas9 enables targeted editing of genomic DNA.",
            "Elephants show evidence of grief and self-recognition in mirror tests.",
            "The axolotl can regenerate limbs, heart tissue, and parts of its brain.",
            "Coral reefs form through symbiosis between coral polyps and algae.",
            "Mangroves stabilize coastal sediments and shelter juvenile fish.",
            "Arctic terns migrate roughly from pole to pole each year.",
            "The platypus is one of a few mammals that lay eggs rather than bearing live young.",
            "Whale songs can travel across oceans at low frequencies.",
            "Penguins are flightless birds that swim using their wings as flippers.",
            "Plants release oxygen as a byproduct of photosynthesis.",
            "The venom of the box jellyfish is among the deadliest in the ocean.",
            "Some tortoises live for over a century in captivity.",
            "Chameleons change color primarily for communication and temperature regulation.",
            "The axolotl is a neotenic salamander native to lakes near Mexico City.",
            "Bats navigate using echolocation and ultrasonic calls.",
            "Dolphins exhibit culture, teaching, and distinctive signature whistles.",
            # Physics (60-79)
            "Light travels at approximately 299,792,458 meters per second in vacuum.",
            "Sound requires a medium to propagate, unlike light.",
            "Gravitational waves are ripples in spacetime predicted by general relativity.",
            "Black holes have an event horizon from which no light can escape.",
            "The Higgs boson was confirmed at CERN in 2012.",
            "Quantum entanglement produces correlations between separated particles.",
            "Nuclear fusion powers the Sun and other main-sequence stars.",
            "Entropy in a closed system tends to increase over time.",
            "The electromagnetic spectrum ranges from radio waves to gamma rays.",
            "Einstein's theory of general relativity describes gravity as spacetime curvature.",
            "Supernovae produce most elements heavier than iron in the universe.",
            "Pulsars are rotating neutron stars that emit beamed electromagnetic radiation.",
            "The cosmic microwave background is the afterglow of the Big Bang.",
            "Dark matter interacts gravitationally but not through electromagnetic force.",
            "Superconductors conduct electricity without resistance below a critical temperature.",
            "The Heisenberg uncertainty principle limits simultaneous position-momentum knowledge.",
            "Wave-particle duality is a foundational concept in quantum mechanics.",
            "The expansion of the universe is accelerating due to dark energy.",
            "Antimatter has the same mass as regular matter but opposite charge.",
            "A photon is the quantum of the electromagnetic field.",
        )
    )
)

VECTOR_DISTRACTORS: tuple[dict[str, str], ...] = (
    {
        "doc_id": "x001",
        "text": "The weather in Tokyo tends to be seasonal with warm humid summers.",
    },
    {
        "doc_id": "x002",
        "text": "Jazz music originated in New Orleans in the early twentieth century.",
    },
    {"doc_id": "x003", "text": "The square root of two is an irrational number."},
    {"doc_id": "x004", "text": "A standard chess board has 64 squares arranged in an 8x8 grid."},
    {"doc_id": "x005", "text": "The Fibonacci sequence begins 1, 1, 2, 3, 5, 8, 13, 21."},
    {"doc_id": "x006", "text": "A sonnet traditionally has fourteen lines of iambic pentameter."},
    {"doc_id": "x007", "text": "The color wheel places primary colors at equidistant points."},
    {"doc_id": "x008", "text": "A musical octave contains twelve semitones in the western scale."},
)


__all__ = [
    "REST_CORPUS",
    "REST_DISTRACTORS",
    "SHELL_CANNED",
    "VECTOR_DISTRACTORS",
    "VECTOR_INDEX",
]
