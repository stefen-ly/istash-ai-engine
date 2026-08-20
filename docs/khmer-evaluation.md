# Khmer response evaluation

Use this small set after prompt, parameter, or model changes. Send each question
through `POST /internal/v1/ai/generate` with the normal internal authentication and
a system prompt requesting a Cambodian Khmer personal-finance answer.

## Questions

1. `សួស្តី`
2. `តើខ្ញុំគួររៀបចំថវិកាប្រចាំខែយ៉ាងដូចម្តេច?`
3. `តើខ្ញុំអាចសន្សំប្រាក់បានច្រើនជាងមុនយ៉ាងដូចម្តេច?`
4. `ខ្ញុំចំណាយលើសថវិកាអាហារខែនេះ តើខ្ញុំគួរធ្វើអ្វី?`
5. `តើអ្វីជាភាពខុសគ្នារវាងចំណូល និងការចំណាយ?`
6. `ខ្ញុំចង់សន្សំប្រាក់សម្រាប់ទិញកុំព្យូទ័រ តើគួរចាប់ផ្តើមយ៉ាងដូចម្តេច?`

## Review rubric

Score each category from 1 (poor) to 5 (excellent):

- Grammar
- Naturalness for Cambodian users
- Correct meaning and subject/object relationships
- Financial usefulness
- No invented personal facts
- Consistent iStash terminology
- Conciseness

Record the configured model and generation options with the results. Compare
models using the same prompts and settings, and have a native Cambodian Khmer
speaker review naturalness before changing the production model.
