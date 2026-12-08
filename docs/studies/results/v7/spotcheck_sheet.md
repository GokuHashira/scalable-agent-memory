# V7 spot check: 20 LoCoMo answers (seed 0)

Fill `human` with Y (correct) or N. Official = gpt-oss-20b, second = Qwen3-32B-AWQ.

| # | run | type | question | gold | answer (final line) | official | second | human |
|---|---|---|---|---|---|---|---|---|
| 1 | hybrid | temporal | When did Audrey move to a new place? | June 2023 | Final answer: 26 June 2023 | Y | Y | Y |
| 2 | one_hop | single-hop | What did John organize with his friends on May 8, 2022? | A tournament for CS:GO | Final answer: The information is not available. | N | N | N |
| 3 | bm25 | single-hop | What did Melanie do after the road trip to relax? | Went on a nature walk or hike | The conversation does not provide enough information to determine what specific activity Melanie did after the road trip. | N | N | N |
| 4 | dense | single-hop | What is John's main focus in local politics? | Improving education and infrastructure | Final answer: John's main focus in local politics is education reform and infrastructure development. | Y | Y | Y |
| 5 | summary_first | adversarial | What kind of flowers does Andrew have a tattoo of? | The conversation does not contain this information. | Final answer: The information is not available. | Y | Y | Y |
| 6 | one_hop | single-hop | How did the flood impact the homes in John's old area? | Lots of homes were ruined. | Final answer: The flood ruined many homes in John's old area, and the poor infrastructure worsened the damage. | Y | Y | Y |
| 7 | one_hop | adversarial | What did Dave receive as a gift from another artist? | The conversation does not contain this information. | Final answer: The information is not available. | Y | Y | Y |
| 8 | hybrid | adversarial | What did James learn to make in the chemistry class besides omelette and meringue? | The conversation does not contain this information. | The information is not available. | Y | Y | Y |
| 9 | one_hop | adversarial | How did James relax in his free time on 9 July, 2022? | The conversation does not contain this information. | The information is not available. | Y | Y | Y |
| 10 | hybrid | open-domain | Does James live in Connecticut? | Likely yes | The information is not available. | N | N | N |
| 11 | summary_first | single-hop | What cause did the 5K charity run organized by John support? | veterans and their families | Final answer: helping veterans and their families. | Y | Y | Y |
| 12 | dense | temporal | When did Caroline draw a self-portrait? | The week before 23 August 2023 | Caroline drew a self-portrait last week before 23 August 2023. | Y | Y | Y |
| 13 | summary_first | multi-hop | What is Joanna inspired by? | Personal experiences,her own journey ofself discovery, Nate,nature, validation,stories about findingcourage and takingrisks, people she knows, stuff she sees, i | Joanna is inspired by personal experiences, self-discovery, nature, hiking, and Tilly, a stuffed animal that helps her stay focused and brings her joy. | N | N | Y |
| 14 | bounded | adversarial | What was the setback Tim faced in his coding project on 21 November, 2023? | The conversation does not contain this information. | Final answer: The information is not available. | Y | Y | Y |
| 15 | dense | temporal | When did John take a road trip to the Pacific Northwest? | 2022 | John took a road trip to the Pacific Northwest in 2022. | Y | Y | Y |
| 16 | bounded | single-hop | What does Caroline's drawing symbolize for her? | Freedom and being true to herself. | Caroline's drawing symbolizes freedom, authenticity, and the importance of staying true to oneself and embracing her womanhood. | Y | Y | Y |
| 17 | bm25 | temporal | When did Evan start lifting weights? | October 2022 | 8 October 2022 | Y | Y | Y |
| 18 | dense | single-hop | How did Evan start his transformation journey two years ago? | Changed his diet and started walking regularly | Final answer: Evan started his transformation journey two years ago by changing his diet and starting to walk regularly. | Y | Y | Y |
| 19 | summary_first | single-hop | Why did Jon decide to start his dance studio? | He lost his job and decided to start his own business to share his passion. | Jon decided to start his dance studio because he was passionate about dance, wanted to live a life aligned with his values, found joy in dancing, and wanted to  | N | N | N |
| 20 | bounded | single-hop | What is Calvin excited about after the tour? | exploring and growing his brand | Final answer: Calvin is excited about performing in Boston after the tour. | N | N | N |

Human agreement: official judge 19/20, second judge 19/20. Disagreements: #13 (official N, second N, human Y).
