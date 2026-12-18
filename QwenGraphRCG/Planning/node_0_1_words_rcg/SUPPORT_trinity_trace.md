---
id: qwen_graph_rcg.words_rcg.support.trinity_trace
---

# SUPPORT — trinity_trace

Three-Qwen Trinity (`state` -> `context` -> `service`) + Leaf Coder + `CHECK_0_1_words_rcg.py` trace.

## Tick 1 (CHECK reward=`0.0`)

### State Core (`8.46 tok/s`, `59.9C`)
```json
```json
{
  "WordEntry": {
    "class": "WordEntry",
    "constructor_params": {
      "lang": "str",
      "spelling": "str",
      "form": "str",
      "origin_file": "str"
    },
    "field_attributes": {
      "lang": "str",
      "spelling": "str",
      "form": "str",
      "origin_file": "str"
    }
  },
  "WordMatch": {
    "class": "WordMatch",
    "constructor_params": {
      "span": "tuple",
      "entry": "WordEntry"
    },
    "field_attributes": {
      "span": "tuple",
      "entry": "WordEntry"
    }
  },
  "load_lang_adapter": {
    "function": "load_lang_adapter",
    "parameters": {
      "lang": "str"
    },
    "return_type": "module"
  },
  "
```

### Context Core (`8.79 tok/s`, `58.9C`)
```json
```json
{
  "module_boundaries": {
    "shared_data_shapes_engine": [
      "WordEntry",
      "WordMatch",
      "load_lang_adapter",
      "build_word_table"
    ],
    "language_adapters": [
      "langs.<lang>.words_adapter"
    ]
  },
  "dynamic_import_patterns": [
    "langs.<lang>.words_adapter"
  ],
  "architectural_invariants": [
    "load_lang_adapter dynamically imports language-specific adapters",
    "build_word_table uses language-specific adapters to build word tables"
  ],
  "forbidden_hardcoded_assumptions": [
    "no hardcoded paths or filenames",
    "no hardcoded language names or forms"
  ]
}
```
```

### Service Core (`8.89 tok/s`, `59.9C`)
```json
```json
{
  "function_signatures": {
    "WordEntry": {
      "class": "WordEntry",
      "constructor_params": {
        "lang": "str",
        "spelling": "str",
        "form": "str",
        "origin_file": "str"
      },
      "field_attributes": {
        "lang": "str",
        "spelling": "str",
        "form": "str",
        "origin_file": "str"
      }
    },
    "WordMatch": {
      "class": "WordMatch",
      "constructor_params": {
        "span": "tuple",
        "entry": "WordEntry"
      },
      "field_attributes": {
        "span": "tuple",
        "entry": "WordEntry"
      }
    },
    "load_lang_adapter": {
      "function": "load_lang_adapter",
      "parameters": {
        "lang": "str"
      },
      "return_type":
```

### CHECK_0_1_words_rcg.py (`rc=1`)
```text
Traceback (most recent call last):
  File "~/DevboxMount/Programming/LOCAL/QwenGraphRCG/Planning/node_0_1_words_rcg/CHECK_0_1_words_rcg.py", line 156, in <module>
    run_checks()
    ~~~~~~~~~~^^
  File "~/DevboxMount/Programming/LOCAL/QwenGraphRCG/Planning/node_0_1_words_rcg/CHECK_0_1_words_rcg.py", line 133, in run_checks
    matches = words.identify_program_words("mocklang", "for ... my_var + len ... String.trim", table)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: module 'parts.words' has no attribute 'identify_program_words'
```

## Tick 2 (CHECK reward=`0.0`)

### State Core (`8.98 tok/s`, `59.9C`)
```json
```json
{
  "WordEntry": {
    "class": "WordEntry",
    "constructor": {
      "parameters": [
        {"name": "lang", "type": "str"},
        {"name": "spelling", "type": "str"},
        {"name": "form", "type": "str"},
        {"name": "origin_file", "type": "str"}
      ]
    },
    "fields": {
      "lang": {"type": "str"},
      "spelling": {"type": "str"},
      "form": {"type": "str"},
      "origin_file": {"type": "str"}
    }
  },
  "WordMatch": {
    "class": "WordMatch",
    "constructor": {
      "parameters": [
        {"name": "span", "type": "tuple"},
        {"name": "entry", "type": "WordEntry"}
      ]
    },
    "fields": {
      "span
```

### Context Core (`8.47 tok/s`, `59.9C`)
```json
```json
{
  "module_boundaries": {
    "parts.words": {
      "classes": ["WordEntry", "WordMatch"],
      "functions": ["load_lang_adapter", "build_word_table"]
    },
    "langs.<lang>.words_adapter": {
      "functions": ["read_grammar_words", "read_implicit_words"]
    }
  },
  "dynamic_import_patterns": {
    "langs.<lang>.words_adapter": {
      "module_name_pattern": "langs.{lang}.words_adapter"
    }
  },
  "architectural_invariants": {
    "language_adapters": {
      "requirement": "Each language must have a corresponding adapter in langs/<lang>/words_adapter.py"
    },
    "word_table_construction": {
      "requirement": "The word table must include both grammar words and implicit library words"
    }
  },
  "forbidden_hardcoded_assumptions": {
    "language_names": {
      "
```

### Service Core (`8.46 tok/s`, `59.9C`)
```json
```json
{
  "function_signatures": {
    "load_lang_adapter": {
      "module": "langs.<lang>.words_adapter",
      "function": "load_lang_adapter",
      "parameters": [
        {"name": "lang", "type": "str"}
      ],
      "return_type": "module"
    },
    "build_word_table": {
      "module": "parts.words",
      "function": "build_word_table",
      "parameters": [
        {"name": "lang", "type": "str"},
        {"name": "lang_sources_dir", "type": "str"}
      ],
      "return_type": "dict"
    },
    "read_grammar_words": {
      "module": "langs.<lang>.words_adapter",
      "function": "read_grammar_words",
      "parameters": [
        {"name": "lang_sources_dir", "type": "str"}
      ],
      "return_type": "list[WordEntry
```

### CHECK_0_1_words_rcg.py (`rc=1`)
```text
Traceback (most recent call last):
  File "~/DevboxMount/Programming/LOCAL/QwenGraphRCG/Planning/node_0_1_words_rcg/CHECK_0_1_words_rcg.py", line 156, in <module>
    run_checks()
    ~~~~~~~~~~^^
  File "~/DevboxMount/Programming/LOCAL/QwenGraphRCG/Planning/node_0_1_words_rcg/CHECK_0_1_words_rcg.py", line 137, in run_checks
    assert [x.span for x in matches] == [(1, 0, 3), (2, 11, 12), (2, 13, 16), (3, 4, 15)]
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError
```

## Tick 3 (CHECK reward=`0.0`)

### State Core (`8.64 tok/s`, `58.9C`)
```json
```json
{
  "WordEntry": {
    "class": "WordEntry",
    "constructor_params": {
      "lang": "str",
      "spelling": "str",
      "form": "str",
      "origin_file": "str"
    },
    "field_attributes": {
      "lang": "str",
      "spelling": "str",
      "form": "str",
      "origin_file": "str"
    }
  },
  "WordMatch": {
    "class": "WordMatch",
    "constructor_params": {
      "span": "tuple",
      "entry": "WordEntry"
    },
    "field_attributes": {
      "span": "tuple",
      "entry": "WordEntry"
    }
  },
  "load_lang_adapter": {
    "function": "load_lang_adapter",
    "parameters": {
      "lang": "str"
    },
    "return_type": "module"
  },
  "
```

### Context Core (`8.92 tok/s`, `60.9C`)
```json
```json
{
  "module_boundaries": {
    "shared_data_shapes": {
      "path": "shared_data_shapes.py",
      "classes": ["WordEntry", "WordMatch"]
    },
    "engine_parts": {
      "path": "engine_parts.py",
      "functions": ["load_lang_adapter", "build_word_table"]
    }
  },
  "dynamic_import_patterns": {
    "language_adapters": {
      "pattern": "langs.<lang>.words_adapter",
      "description": "Imports language-specific adapters dynamically based on the language code."
    }
  },
  "architectural_invariants": {
    "language_specific_adapters": {
      "invariant": "Each language must have a corresponding adapter in the 'langs' directory.",
      "description": "This ensures that the system can handle multiple languages by loading the appropriate adapter dynamically."
    },
    "word_table_construction": {
      "invariant": "The word table must include
```

### Service Core (`8.39 tok/s`, `59.9C`)
```json
```json
{
  "function_signatures": {
    "WordEntry": {
      "class": "WordEntry",
      "constructor_params": {
        "lang": "str",
        "spelling": "str",
        "form": "str",
        "origin_file": "str"
      },
      "field_attributes": {
        "lang": "str",
        "spelling": "str",
        "form": "str",
        "origin_file": "str"
      }
    },
    "WordMatch": {
      "class": "WordMatch",
      "constructor_params": {
        "span": "tuple",
        "entry": "WordEntry"
      },
      "field_attributes": {
        "span": "tuple",
        "entry": "WordEntry"
      }
    },
    "load_lang_adapter": {
      "function": "load_lang_adapter",
      "parameters": {
        "lang": "str"
      },
      "return_type":
```

### CHECK_0_1_words_rcg.py (`rc=1`)
```text
Traceback (most recent call last):
  File "~/DevboxMount/Programming/LOCAL/QwenGraphRCG/Planning/node_0_1_words_rcg/CHECK_0_1_words_rcg.py", line 156, in <module>
    run_checks()
    ~~~~~~~~~~^^
  File "~/DevboxMount/Programming/LOCAL/QwenGraphRCG/Planning/node_0_1_words_rcg/CHECK_0_1_words_rcg.py", line 133, in run_checks
    matches = words.identify_program_words("mocklang", "for ... my_var + len ... String.trim", table)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: module 'parts.words' has no attribute 'identify_program_words'
```
