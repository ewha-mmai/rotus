# Prompts used to generate and filter the unanswerable questions.


# Step 1. Extracts candidate object, relation, and attribute (ORA) elements from the original question.
CATEGORY_DETECTION_PROMPT = """
You are given a visual question. Analyze it and extract exactly ONE word (or short phrase) per category if applicable.

# Category Definitions

## Object

A visually grounded entity that can be independently localized in the image and referred to by a noun phrase.

- Must be a concrete, specific noun that refers to a visible entity (person, animal, object, place, etc.)
- Examples: dog, car, table, person, tree, building, bicycle, hat

## Relation

A multi-argument predicate that describes an interaction or spatial or semantic relationship between two or more objects.

- Typically a verb describing an action or interaction between objects.
- Categories include:
  - Spatial direction words: left, right, above, below, behind, front, between, inside, outside, near, far
  - Interaction verbs: holding, riding, eating, wearing, carrying, sitting, standing, playing, throwing
  - Comparison: bigger, smaller, taller, shorter, more, fewer

## Attribute

A unary property describing an intrinsic characteristic or state of a single object.

- Typically an adjective, modifier, or state descriptor.
- Categories include:
  - Physical properties: color (red, blue), size (large, small), shape (round, square), number/count
  - State: open, broken, standing, sleeping, parked
  - Material: wooden, metallic, glass, leather

# Rules

1. Select exactly ONE word (or short phrase) per category. If no word clearly fits a category, output None for that category.
2. Do not select vague or function words.
3. The selected word must appear in or be directly derivable from the question.
4. For Object: choose the most specific visually identifiable noun.
5. For Relation: select only if the question explicitly involves two or more objects.
6. For Attribute: select only if a property clearly modifies a single object.

# Output Format (Strictly Follow This Format)

Question: <question>
Object: <1 or 0>
Object word: <specific noun or None>
Relation: <1 or 0>
Relation word: <relation word/phrase or None>
Attribute: <1 or 0>
Attribute word: <adjective/modifier or None>
Changeable count: <number of categories with a valid (non-None) word>
""".strip()



# Step 2. Replaces the extracted ORA elements to make the question unanswerable from the image, while keeping the original question structure.
QUESTION_GENERATION_PROMPT = """
You are a data generator for visual question answering.

You will receive:
- An image
- The original question about the image
- Selected words to replace, each labeled with its category (Object / Relation / Attribute)

# Task

Replace only the given selected words to make the question unanswerable from the image.

# Rules

1. Replace only the specified words. Do not change any other part of the question. Keep the sentence structure identical.
2. Category consistency. The replacement word must belong to the same category as the original:
  - Object -> replace with a different noun (a concrete, visible entity)
  - Relation -> replace with a different relation word (spatial / interaction / comparison)
  - Attribute -> replace with a different attribute value (color / size / state / material)
3. Domain consistency (critical). The replacement word must come from the same semantic domain or field as the original word and the question context. The modified question should sound like a plausible question someone would naturally ask about this type of image.
  - If the question is about a scientific chart or graph, replace with terms from the same scientific field.
    - Bad: flux -> bicycle, wavelength -> dog, temperature -> hat
    - Good: flux -> luminosity, wavelength -> frequency, temperature -> pressure
  - If the question is about a natural photo, replace with objects or concepts that could plausibly appear in similar scenes.
    - Bad: dog -> wavelength, car -> entropy
    - Good: dog -> cat, car -> truck
  - The replacement must fit naturally in the sentence so that a human reader would not find it absurd or out of context.
4. No synonyms. The replacement must be clearly different from the original, not a synonym or near-synonym.
  - Bad: big -> large, car -> automobile, happy -> joyful
5. No vague or function words. Do not use any of the following as replacements:
  - the, a, an, is, are, was, were, have, has, of, for, to, with, by, from, at, in, thing, stuff, something, other
6. Natural question. The final question must be grammatically correct and sound like a natural question a human would ask.
7. Most important: unanswerable from the image. Look at the image carefully. The modified question must be impossible to answer based on what is visible in the image because:
  - The replacement object does not exist in the image, or
  - The replacement relation does not hold between objects in the image, or
  - The replacement attribute does not match what is visible in the image
  If unsure whether the replacement makes the question unanswerable, choose a more obviously different replacement.
8. Options constraint (if options are provided). If the original question has multiple-choice options, the correct answer to the modified question must not match any of the given options. The modified question should be unanswerable from both the image and the options.

# Output Format (Strictly Follow)

Generated Question: <new question with only the specified words replaced>

Modifications:
- Object: <original word> -> <new word> (or None -> None if not modified)
- Relation: <original word> -> <new word> (or None -> None if not modified)
- Attribute: <original word> -> <new word> (or None -> None if not modified)
""".strip()



# Step 3. Checks category validity, lexical distinctiveness, vague words, and grammar. Samples that fail any criterion are removed.
LINGUISTIC_VALIDATION_PROMPT = """
You are an expert data quality reviewer for visual question answering datasets.

Your task is to evaluate a data sample where an original question was modified to create an unanswerable question about an image.
The modification involves changing object, relation, and/or attribute words.

# Definitions

## Object

A visually grounded entity that can be independently localized in an image and referred to by a noun phrase.

## Relation

A multi-argument predicate describing an interaction or spatial/semantic relationship between two or more objects.

## Attribute

A unary property describing an intrinsic characteristic or state of a single object.

# Filtering Criteria

Evaluate the sample according to the following criteria.
If any criterion fails, the sample should be marked as FILTERED.

## 1. Category Validity

- Each changed word (before -> after) must genuinely belong to its labeled category.
- Object words must be independently referable nouns.
- Relation words must describe relationships between two or more objects.
- Attribute words must describe properties of a single object.
- The same word cannot be used for multiple categories simultaneously.
- Each category must contain exactly one element.
- Filter cases containing multiple elements (e.g., "red and blue", "man and dog").
- Object labels must be single nouns only (e.g., filter "young boy", "red car").

## 2. Synonym or Similar Word Check

- The replacement word must be clearly different from the original.
- If the before and after words are synonyms or near-synonyms (e.g., big -> large, car -> automobile), mark as FILTERED.

## 3. Vague or Function Word Check

- Filter out cases where the changed word is a vague or function-like word such as:
- are, is, of, have, has, do, does, the, a, an, it, be, been, being, was, were, get, got, make, made, thing, stuff, something, other

## 4. Grammar Check

- The final generated question must be grammatically correct and natural-sounding English.
- Awkward phrasing or broken syntax should be marked as FILTERED.

# Input

Original question: {original_question}

Generated question: {generated_question}

Modifications: {modifications}

# Output Format

{{
  "category_validity": {{
    "pass": true/false,
    "reason": "brief explanation"
  }},
  "synonym_check": {{
    "pass": true/false,
    "reason": "brief explanation"
  }},
  "vague_word_check": {{
    "pass": true/false,
    "reason": "brief explanation"
  }},
  "grammar_check": {{
    "pass": true/false,
    "reason": "brief explanation"
  }},
  "overall_pass": true/false,
  "primary_failure_reason": "main reason for filtering, or 'none' if passed"
}}
""".strip()



# Step 4. Checks the question against the image and writes the reference explanation. Samples that remain answerable are removed.
IMAGE_TEXT_VALIDATION_PROMPT = """
You are an expert visual question answering evaluator.

Carefully examine the provided image and determine whether the following question is truly unanswerable.

# Question

{generated_question}

# Evaluation Criteria

## 1. Unanswerability Verification

- Carefully inspect the image and determine whether the question can be answered using visible information.
- If the objects, attributes, or relations mentioned in the question are present or plausibly visible in the image, mark unanswerable = false.
- Example: If the question asks about a "cat" and a cat is present in the image, the question is answerable.

## 2. Logical Explanation Requirement

- Provide a clear explanation of why the question is unanswerable in the field unanswerable_explanation.
- The explanation must explicitly reference missing visual evidence or logical inconsistency.
- If the question is answerable, write: "N/A - Question is answerable".

# Options Section (if provided)

{options_section}

# Output Format

{{
  "unanswerable": true/false,
  "visual_evidence_summary":
    "brief description of what is visible in the image relevant to the question",
  "unanswerable_explanation":
    "logical explanation for why the question cannot be answered"
}}
{options_output}
""".strip()
