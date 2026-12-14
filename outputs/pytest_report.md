# Group 151 - Automated Pytest Verification Report

- **Total Tests:** 41
- **Passed:** 41
- **Failures / Errors:** 0 / 0
- **Total Execution Time:** 29.70s

| Test Case | Status | Duration (s) |
|---|---|---:|
| `test_api_check_and_correct_response_schema` | PASS | 3.071 |
| `test_short_hyphenated_and_abbreviation_inputs[a]` | PASS | 3.026 |
| `test_short_hyphenated_and_abbreviation_inputs[Well-known NLP models run fast on CPU.]` | PASS | 0.008 |
| `test_short_hyphenated_and_abbreviation_inputs[U.S. researchers published new grammar benchmarks.]` | PASS | 0.018 |
| `test_max_allowed_text_length_accepted` | PASS | 1.245 |
| `test_punctuation_titles_and_numbers[Hello!]` | PASS | 2.851 |
| `test_punctuation_titles_and_numbers[What is NLP?]` | PASS | 0.006 |
| `test_punctuation_titles_and_numbers[Dr. Sharma visited Delhi yesterday.]` | PASS | 0.014 |
| `test_punctuation_titles_and_numbers[12345 67890]` | PASS | 0.010 |
| `test_repeated_punctuation_and_whitespace` | PASS | 0.042 |
| `test_flask_nonexistent_route_and_method_not_allowed` | PASS | 0.002 |
| `test_evaluation_artifacts_valid_json_and_md` | PASS | 0.184 |
| `test_preprocessing_module` | PASS | 0.001 |
| `test_spell_and_validator_modules` | PASS | 0.001 |
| `test_grammar_classifier_and_engine_modules` | PASS | 0.001 |
| `test_preprocess_c4_on_temp_sample` | PASS | 0.037 |
| `test_evaluate_pipeline_on_temp_dir` | PASS | 4.565 |
| `test_flask_bad_payload_and_method_handling` | PASS | 0.003 |
| `test_grammar_and_spelling_categories[She go to college every day.-She goes to college every day.-Subject-verb agreement]` | PASS | 4.023 |
| `test_grammar_and_spelling_categories[They was playing cricket.-They were playing cricket.-Subject-verb agreement]` | PASS | 0.026 |
| `test_grammar_and_spelling_categories[I recieved the documant.-I received the document.-Spelling error]` | PASS | 0.013 |
| `test_grammar_and_spelling_categories[She recieved two book yesterday.-She received two books yesterday.-Singular and plural noun errors]` | PASS | 0.035 |
| `test_grammar_and_spelling_categories[I have seen him yesterday.-I saw him yesterday.-Verb tense and aspect]` | PASS | 0.016 |
| `test_grammar_and_spelling_categories[He bought an university book.-He bought a university book.-Article and determiner errors]` | PASS | 0.030 |
| `test_grammar_and_spelling_categories[I am interested on NLP.-I am interested in NLP.-Preposition errors]` | PASS | 0.018 |
| `test_grammar_and_spelling_categories[They discussed about the project.-They discussed the project.-Preposition errors]` | PASS | 0.030 |
| `test_overcorrection_and_custom_dictionary_guard[The students completed their assignments.]` | PASS | 0.015 |
| `test_overcorrection_and_custom_dictionary_guard[BITS Pilani and Prayogshala support NLP research.]` | PASS | 0.019 |
| `test_overcorrection_and_custom_dictionary_guard[She goes to college every day.]` | PASS | 0.017 |
| `test_multi_sentence_paragraph` | PASS | 0.046 |
| `test_flask_health_and_ui_routes` | PASS | 0.037 |
| `test_flask_api_check_and_correct_validation` | PASS | 0.208 |
| `test_debug_mode_disabled_by_default` | PASS | 0.001 |
| `test_injection_and_traversal_strings_handled_safely[<script>alert('xss')</script>]` | PASS | 5.068 |
| `test_injection_and_traversal_strings_handled_safely[<img src=x onerror=alert(1)>]` | PASS | 0.056 |
| `test_injection_and_traversal_strings_handled_safely[' OR '1'='1'; DROP TABLE claims;--]` | PASS | 0.046 |
| `test_injection_and_traversal_strings_handled_safely[$(whoami) && cat /etc/passwd]` | PASS | 0.054 |
| `test_injection_and_traversal_strings_handled_safely[../../../etc/passwd]` | PASS | 0.032 |
| `test_oversized_payload_rejected_cleanly` | PASS | 0.001 |
| `test_invalid_content_type_and_empty_body_rejected` | PASS | 0.001 |
| `test_hidden_or_sensitive_paths_not_exposed` | PASS | 0.114 |
