/// Binary: JFLEG-based data generation + logistic regression training.
///
/// Uses ~300 real ESL sentences from the JFLEG grammar correction dataset:
///   - ERROR_SENTENCES (from dev.src): real learner errors → lints are valid
///   - CLEAN_SENTENCES (from dev.ref0): human-corrected → lints are false positives
///
/// Trains a 64-dim logistic regression model via batch gradient descent with
/// class-weighted loss, learning rate decay, and L2 regularization.
/// Writes converged weights to `model_weights.bin`.
///
/// Run: `cargo run --bin train`

// Re-use the featurize function from the library crate.
#[path = "featurize.rs"]
mod featurize;
#[path = "rewrite_templates.rs"]
mod rewrite_templates;
#[path = "rewrite.rs"]
mod rewrite;

use featurize::featurize;
use harper_core::linting::{LintGroup, LintKind, Linter, Suggestion};
use harper_core::spell::FstDictionary;
use harper_core::{remove_overlaps, Dialect, Document};
use rewrite::{
    derive_hard_negative_rewrites, derive_negative_rewrite, featurize_rewrite, generate_rewrite_candidates,
    passes_semantic_guardrails,
    REWRITE_FEATURE_DIM,
};
use std::collections::HashMap;
use std::fs;
use std::io::Write;

const FEATURE_DIM: usize = 64;
const LINT_HIDDEN_DIM: usize = 32;
const EPOCHS: usize = 500;
const INITIAL_LR: f32 = 0.01;
const LAMBDA: f32 = 0.001; // L2 regularization strength
const GRAPH_BINS: usize = 10;
const REWRITE_FEATURE_DIM_CONST: usize = 12;
const REWRITE_HIDDEN_DIM: usize = 8;
const REWRITE_EPOCHS: usize = 300;
const REWRITE_INITIAL_LR: f32 = 0.04;
const REWRITE_LAMBDA: f32 = 0.001;

const REWRITE_SYNTHETIC_SENTENCES: &[&str] = &[
    "We should of left earlier to avoid traffic.",
    "They could of called before arriving.",
    "I would of helped if you had asked.",
    "Irregardless of the weather, the game continued.",
    "Anyways, we can discuss this tomorrow.",
    "The team met in order to review the report.",
    "In order to improve clarity, shorten your sentence.",
    "Due to the fact that it rained, the event moved indoors.",
    "A number of users reported the same issue.",
    "At this point in time, we need a final decision.",
    "Please utilize plain language in user-facing text.",
    "At this point in time we should of already shipped.",
    "A number of stakeholders could of shared feedback sooner.",
    "Due to the fact that tests failed, we would of delayed release.",
    "Anyways, the writers met in order to simplify documentation.",
    "Irregardless, a number of teams utilize this workflow.",
    "In order to be concise, replace wordy phrases.",
    "Due to the fact that budgets changed, plans changed.",
    "At this point in time, they could of revised the draft.",
    "A number of engineers would of preferred a shorter meeting.",
    "It is a beautiful l day outside.",
    "Me and him wants to go for a walk.",
    "Each of the students have their own opinion.",
    "The report says each of the students have a response.",
];

/// JFLEG dev.src — real ESL error sentences (misspellings, grammar, word choice).
/// Lints from these are expected to be valid and shown to users.
const ERROR_SENTENCES: &[&str] = &[
    "Some people might bring good plan to you .",
    "This will give rise to a holistic understanding .",
    "These activities make the community a better place to live in and inculcate these values in all the members .",
    "It means , to understand an war development , you should understand the ideas and cultural moviments that resulted in a particular period , and helped for the occuring of that war , for exemple .",
    "In addition , once he told me that he will never take risks of doing other works because he 's been working for it for 1 2 years and he is already fluent at it .",
    "In my opinion , if they start one subject , never give up .",
    "finally the third cause that birds use a type of internal compass , birds have crystals of the mineral magetite embedded in their break .",
    "However , all of them are limited .",
    "Local communities have the main role of protecting children if such children are their own children or not .",
    "For example , when I was freshman at Meiji University in Japan , my classmetes and I traveled for China .",
    "I would like to initiate , myself , whatever I do on my trip to get much out of my trip .",
    "For exemple , you were working like broadcaster but in the office and city where you are working .",
    "People feel more secure and comfortable to tarvel with their own car rather that changing several public transportation vehicles and reach their destination far later that they would desire .",
    "However , are these things all good to people ?",
    "Thus in concordance with the above I agree whole heartedly that in twenty years there will be fewer cars in use than there are today .",
    "At least I do in my consulting job .",
    "Techology has grown so fast because everyone tries to work on an invention due to some ideas he has developed and concepts that have been applied to this idea from different subject areas .",
    "I stated to have been interest in math , I spent lot of time to solve math problemes and I got good score at exam , it make have more passion about math .",
    "the you ng passes the diseases to a couple of people here the young still enjoying life",
    "I was so mad at the tour so since then I like to travel by myself or without tour .",
    "And it was very easy to me to understand why he always brang bad marks at home .",
    "Usually i do n't want just myself in an unknown place .",
    "I understand people who think that funny movies are more interesting than the others especially when you watch a movie with friends , because it allows to have fun with them .",
    "But about my self im gonna have it to becouse my brother alwys talks about it and i agree with that broad knowledge .",
    "His success belongs to his new try .",
    "Now a days , there are many people who think they are the most important thing and they only have to work for themselves .",
    "He actually changed the way he played in the latter part of his career when he won all those championships .",
    "I have a reason that study English .",
    "In order to get an ecocertification , many wood companies around the world have introduced new ecologically friendly practices .",
    "But , even if this student passes the course , he/she will not be a succesfull lawyer in the future about contracts .",
    "For example they can play football whenever they want but the olders can not .",
    "Therfore , we have to reduced sulfur and nitrogen dioxide .",
    "But if one who majors in art also learns something about natural science , he will be lucky to be equipped with the ability to think more logically .",
    "In my opinion if someone thinks one is more important than other why not to focuse on one ?",
    "so they will be able to get more knowledge in there free time .",
    "There are very successful politicians that never tried somthing new .",
    "However , after prescribed burning , the forests can grow up plentiful , and farmers can get works more than before .",
    "There fore , he likes to do arisky and strainge things and he enjoy it .",
    "Movies and oher television show provides o lot of information about how real life is .",
    "for example : a man whose hobbies is playing football , he must want to play the ball day until night and night until day again .",
    "Because it is allready a fixed data so nobody can creat problem with this type of litreture .",
    "They take responsible the future of their society and the results , it can the most helpful thing for society .",
    "Many people are willing to buy these cars .",
    "the carebendiocside is very harm full for the people .",
    "Ten years ago , a family that consists of five members owns at least two cars and it satisfies the transportation .",
    "I never have stopped myself to think this , but this is a real possibility for the fucture .",
    "If i want to win a case in court in - for example , a case where technical questions are to be considered- it is not enough to just know about the law .",
    "There are more population in every area .",
    "for example when we talk about speed they must anderstand why it is dengures is beteer than if they have axcedant after that they learn .",
    "Successful People are explain any oher mater and discuss any other problem .",
    "Even though she does not have job , she also need car to use pick up her kids or go shopping .",
    "Thus a series of people got together and asked guided to change the schedule and guide could not help accepting their opinions .",
    "Successful people had gone through lots of hardship .",
    "The definication yong or older is not apparent .",
    "by this you can learn gain the knowlegde .",
    "Consequently , I agree the statement with regard to three reasons : effecting of view , face to face with people and the first time .",
    "If not , we do not need to start its procedure .",
    "Newer vehicles are something could fly the sky , then we need't annoy about trafic jams .",
    "Finally , fish farming relates to long term wastefulness whcih can pollute the sea .",
    "and about the new information there is editors .",
    "After this effort , many companies in the world startet actions to get this ecocertify .",
    "In early industry , a lot of warker worked together .",
    "So if you want me to choose right now , I will choose ordinary milk instead of that special kind .",
    "However , this reading passage casts douts on the speaker 's mention .",
    "Afther that they have to find a well-paid job .",
    "For example it happens to me when I studied the concept of inflaction .",
    "in my opinion students need to a knowledge .",
    "Thereby the problem of running out of fuels is out of the question thereby augumenting my view that the number of cars will continue to rise and not decline .",
    "The older man would prefer to enjoy all the time he has , remembering that we live only once .",
    "High cost produces high quality medicine .",
    "Althogh some people say that the treasures are already found .",
    "Also , food chain becomes more stronger that is was before , such as rabbits and hear .",
    "Only by braking out of your normal life you can discover new perspectives in your job and your private area .",
    "Now I have outstanding scores .",
    "As a young person you can do some high risk sports like climbing a mountain , for example , that would be too hard to an old person do .",
    "As well as the knowledge plays also important role in the life , which can be aquired by the understanding the concepts rather than learning the things .",
    "As it is important to see your work in the context of the whole car , he now still benefits from his broadly chosen majors in college .",
    "Other tourists would teach you some tips for the travel with thier experience .",
    "The scraping will causes heat and that heat(energy) will go into the car .",
    "the successful people try to do new things likr any machine can help the people .",
    "But it dengerous , because some driver make trobull with other driver and they when some driver crash their car then streets are busy .",
    "Fish firming uses the lots of special products such as fish meal .",
    "If we have a job we like , we will love to do the job no matter how the job is difficult .",
    "Hence from the very beginning children form this hesitancy from interaction with other people which time only solidifies .",
    "An example that confirms or supports my point is clear in the chinese cars .",
    "the school teachers there the one who take the future of youg genaration so we have to give them to get the better knowledge .",
    "Infact we will need a lot of place were parking all this cars , so we need a lot of project for this incrismt of cars .",
    "But not moving and always keeping to old things cannot improve a persons life .",
    "The gas from cars will destroy the environment of the earth and it will heat earth up .",
    "If students just learn facts , they will forget them soon , but this will not happen so easily if they understand properly the concepts that are behind the facts .",
    "when you be successful you will have a reasons for live .",
    "Because the fashional culture has been changed .",
    "According to me , in order to start the carrier through the success it`s importand to have a solid base , that means knowledge and experience .",
    "Does age actually have an impact on the way you live your own life ?",
    "It provides much wood to the industries .",
    "Therefore , I support the statement that it is more important to understand ideas and concepts than it is to learn facts .",
    "You often find people investing money in inventions only to sustain their own business .",
    "Firstly , I think that communities equal human rerationship .",
    "Second differance between the encylopedia is that there a lot of viruses and hackers in internet and one of the hackers can easily change the informations about any kind of topic .",
    "In this case student learn a concept and it is possible to use in other fields .",
    "For example we can see on the discovery channel in wild life many people are hobbies to learn from the animals .",
    "There is many way for this another examples bottele of juise if its tast bad they make thier shape wonderful like making it colourful .",
    "They behave as though they were just spontaneously praising a product during noring normal conversation .",
    "The new things bring the brainstorm which other people cannot get .",
    "This person guides you through paradise and takes you to wonderfull places .",
    "Third , although the reading passage claims dinosaurs because their bone structure is similar to endothermy , scientist assume that it is not the case .",
    "So the importance of communities in sosiety decreased .",
    "As a result , studies in britain have shown that fluoride increases the activity can lead to more bone density and therefore less bone fractures among the elderly .",
    "That is to say , not all the old things lead to the failure .",
    "and Goverments will not provide a good public transportation system for a many years later .",
    "Think about creates a fire break .",
    "However I still believe that learnng facts are important for student .",
    "Do we consider her as a smart girl ?",
    "Not only this , without a clear understanding of what is being taught , the student would not be able to perform well in the tests .",
    "It so expensive that only those people can do this besides of their allday living .",
    "For example , in 2 0 0 6 world cup form Germany , as many conch wanna term work .",
    "This arguement is not only true now , it is since ages , i want to talk on a live example of Sir .",
    "People also do not do nothing .",
    "I especially practiced for hitting rather than receiving .",
    "In a market economy the price must reflect costs of the product and consumer 's willingness to buy the product .",
    "The age , in my view , sometimes is a barrier to do somethings in life .",
    "Also , the professor indicates prescribed fire should be carful when we use prescribed fire solution .",
    "A younger person however will need to time to define his or her wants in life .",
    "So it is complex , looking after many new employee every year can be difficult .",
    "They can bring that problem to improve for many company that will produce a new product .",
    "Hence , these advertisements may convince people that the brand being advertised is actually the best quality product , when in fact it is not .",
    "Many studies over the last 5 0 years have shown that people who have fluoride in their drinking water are considerably have less cavities than people who have not drinking nonfluoridated water .",
    "Thus , the environmental issue will push more people to consider another way to commute instead of driving a car .",
    "Many scientists searched the area , but they ca n't find particles .",
    "however , many companies joined them and also sell textiles .",
    "It would lead to tremendous air and noise population .",
    "Sceene of violence can affect on them .",
    "This point affect the environment of the world in case of wasting the energy .",
    "Now the market is occupied by lots of cars with varying comforts .",
    "In my opinion , this statement is groundless and the youngsters today do contribute to their communities to a great extent .",
    "Cars became an important thing in our life .",
    "image you salf you are wark in factory just to do one thing like pot taire on car if they fire you you will destroy , becouse u dont know more than pot taire in car .",
    "First of all , the lecture thinks that take the gas tax to reduce the number of gas consumers is not good for economics .",
    "For instance many people use airplane , ship , and train .",
    "the good student must know how to understand and work hard to get the iede .",
    "For example , they can read again if they want , and back to the page that they can not understand or they are impressed .",
    "Its cost is half than other but lifecycle is the same .",
    "Take toys for example , advertisments that target children in particular are the best example of the way advertisements create a false image of the product .",
    "Second , many of cars disadvanteges will ceace or decrease in the comming years , which will rather make it more popular than at the current time .",
    "Many climbers died because the coldness and lack of oxygen .",
    "So we are more successful the day of the exam .",
    "however , I agree that having knowledge is being useful whenever we necessary information .",
    "Maybe at the beginning , but time after timer other animals in the inviroment will choose them as their new food .",
];

/// JFLEG dev.ref0 — human-corrected sentences (already correct).
/// Any lint Harper fires on these is a false positive or low-value nitpick.
const CLEAN_SENTENCES: &[&str] = &[
    "The students must have improved to get the correct view of the grade .",
    "I feel this will give jobs to people because all car companies would have to adjust with this change from gas to water fuel use .",
    "So I think we would not be alive if our ancestors did not develop sciences and technologies .",
    "They would use bicycles due to their relatively cheap cost and minimal need for maintenance .",
    "In addition , students want to learn the language and they want to use it , so when they understand the concepts and the ideas , it will help them to learn the language .",
    "And if you have knowledge in all areas , then it gives you an added advantage to you knowledge level .",
    "In the case of young people , the best way is to study as hard as possible to get better grades so in the future they will have a better chance to find a good job .",
    "Many Scientists obtained clear results of investigations after the facts were on the table , but before they could even begin to theorize about them .",
    "Many people are willing to buy these cars .",
    "They have to consider the negative side of their suggestion .",
    "The first clue is that there are rocks near the coast which are considered to be made by Chinese explorers .",
    "But most of the time it is important because most students are not heard and their thoughts and ideas are very important .",
    "However , his trying still brings him to success .",
    "But in contrast , the professor states in the lecture that it is impossible that the video is not expensive .",
    "Even though she does not have a job , she also needs a car to pick up her kids or go shopping .",
    "Both of these men have dealt with situations in an unconventional manner and the results are plain to see .",
    "He and I are good pals , but we do n't want to get lower scores than each other .",
    "Nowadays , we need a person who is capable of all sorts of work .",
    "So it is complex ; looking after many new employees every year can be difficult .",
    "Examples : If people who were good did something wrong , they could develop into thieves , robbers , or criminals and make problems for other people .",
    "Then , what if the speaker explains the project wrong ?",
    "People also do not do anything .",
    "First , advertisements make me want to puchase things I did n't plan to buy .",
    "For example , when I was a freshman at Meiji University in Japan , my classmates and I traveled to China .",
    "The scraping will cause heat and that heat(energy) will go into the car .",
    "Third , although the passage claims they are dinosaurs because their bone structure is similar to endothermy , scientist assume that it is not the case .",
    "I feel that with the environmentally friendly benefits , and with the attachment that society already has on cars , the benefits will make people keep riding cars .",
    "In general , there are many people in the book .",
    "For older people , the phone 's only function , in some ways , is a job or project , where a master will call on him to help with related jobs .",
    "The communities in general have reckoned that they need support from the young people , they must make a reasonable appeal .",
    "In fact , old buildings are costly to maintain .",
    "For example , when I traveled to France and Italy alone , I met a person in Nice who was a famous producer of the song in Taiwan .",
    "The kids can stay outside every day and play .",
    "Parents now have less time to bring up their children , so grandparents might help them more frequently .",
    "That 's why I will not be as hard as when I am alone .",
    "Now the market is occupied by lots of cars with varying comforts .",
    "This means that the more languages you know , the better you can communicate in and travel to other countries .",
    "I have a reason to study English .",
    "So depending on the study it would be better one way or the other since the thing is to choose the right one .",
    "They behave as though they were just spontaneously praising a product during normal conversation .",
    "This contradicts the passage that it is a bad influence to economics .",
    "In a market economy , the price must reflect the cost of the product and the consumer 's willingness to buy the product .",
    "I am sure that most of the kids knew that this was not the way their parents taught them , because they do not know why it was wrong or why they should do things the ways their parents told them to .",
    "I think they have to get skilled in it .",
    "And I think that young people were more politically engaged in previous times .",
    "Nowadays the drinking of soda is an addiction to most people .",
    "In fact , we will need a lot of space to park all these cars , so we need a project for this .",
    "They can get a great amount of money from these companies .",
    "Hence from the very beginning , children form a hesitancy to interact with other people , which time only solidifies .",
    "Also , the work of the media , television , magazines and other things made for publicity impacts the emotions of many people around the world , encouraging them to buy everything they can .",
    "Establishing connections with other researchers will open the door for new projects .",
    "The definition of young or old is not apparent .",
    "Otherwise , it will be a problem for us to understand certain things in life .",
    "This shows that people are aware of the disadvantages of getting old , and getting less pleasure from life , and try to delay or disguise it in any possible way .",
    "It was obvious after returning that I was tired , and the night is meant to sleep !",
    "However , are these things good to all people ?",
    "It is the main resource that cars need to run .",
    "He might feel afraid or terrible when the same thing happens to him .",
    "While you will be able to help each other and work together after graduating from university .",
    "I also think that the AD is a method to make the people happy , because you can dream .",
    "In the commercials they are all good .",
    "These days our communication is a very good step .",
    "Yes , that 's right , but there are some young people that think about the idealism of their country , about their communities in Indonesia , about their friend who ca n't eat or go to school .",
    "So , to achieve that goal , different techniques are used .",
    "This is because of their knowledge on many subjects .",
    "Eventually some of them wanted to buy the product .",
    "And when you order a Big Mac , and see the size of it , it 's nothing compared to what you see in commercials , so anytime I see one , I feel like throwing it in their face .",
    "Natural disasters will always bring damage to the economy .",
    "One good way to be safe and have a good time is to travel with a group , and find a good tour guide .",
    "I think that young people are not able to think as deeply on things as older people .",
    "Because if I study in this way , I will gain so much , and I also will have a lot of information from the books .",
    "This creates people to fall into peer pressure .",
    "Although the few lucky ones struck gold , most of the people simply vanished as they left their homes , only to be forgotten , and some of them even developed obsessions for the western mirage .",
    "If they take responsibility for the future of society and the results , it may be the most helpful thing for society .",
    "So the importance of communities in society decreased .",
    "The fact of the matter is that a lot of academic subjects can not be used separately .",
    "When I was a senior high school student , I spent all of my time studying for tests .",
    "So in this field , it is very important to understand all the concepts and ideas they gave us and use them to solve problems .",
    "Comsumers are not likely to buy a pair of trousers when the claim is that they will increase capacity to fly .",
    "If there are specialized doctors that have done the operation often , he becomes talented in his job .",
    "So , the conclusion is clear .",
    "Second , the amount of treasure locations is implausibly large .",
    "As a result , studies in Britain have shown that fluoride increases the activity that can lead to more bone density and , therefore , less bone fractures among the elderly .",
    "Also , most people prefer to entertain athletics rather than the arts .",
    "According to me , there are two kind of studies : the highly technical ones and the others .",
    "To my surprise , nothing happened .",
    "For example , last month I bought a product for skin because the advertising got my attention .",
    "And details are the key element here , especially in the academic domain .",
    "When a talk about research , I mean ask people that had the product , like friends , family , or go to forums on the Internet .",
    "And a rolling stone gathers no moss , says proverb .",
    "Think about and create a fire escape plan .",
    "Nowadays , there are many people who think they are the most important thing and they only have to work for themselves .",
    "Of course , local businesses that depended on park visitors suffered as a result .",
    "The product is always presented in a perfect way .",
    "For example , if I want to win a case in court in which technical questions are to be considered , it is not enough to just know about the law .",
    "For example , they do not like to wait .",
    "There cannot be any bothering and hassle .",
    "Most of the actors , soldiers , workers , and students , are young people .",
    "Some people dislike traveling in groups , having to follow strict time schedules , and following rules .",
    "For example , no one is going to ask his personal doctor , which he sees when he has a flu , if he can also perform heart surgery or transplant organs .",
    "For this reason , the number of cars would decrease in the future .",
    "There are bigger populations everywhere .",
    "And young people spend more time on their lifestyles .",
    "At least I do in my consulting job .",
    "Broad knowledge on may subjects is not possible to acquire .",
    "You will face huge difficulties in life if you do n't know at least something from every subject .",
    "For example , my parents went on a group tour to my country of Korea last summer .",
    "While air travel has increased in recent years , there has been no decrease in car travel or car sales .",
    "But it is very different from that one in the passage .",
    "Therefore , I support the statement that it is more important to understand ideas and concepts than it is to learn facts .",
    "It may spoil the health , also .",
    "This point affects the environments of the world in the case of wasting the energy .",
    "The older man would prefer to enjoy all the time he has , remembering that we live only once .",
    "So , I disagree with the statement and I think it is much better to specialize in one specific subject than to have a broad knowledge of many academic subjects .",
    "Thus , even today , sex is considered as the least important topic in may parts of India .",
    "In simple words , they say they lost their appeal .",
    "Many people surrounding you admire your knowledge , and try to get familiar with you .",
    "Of course , things are new and very risky .",
    "The facts were n't as important as the context .",
    "And people are not ready to pay the taxes .",
    "Hence , these advertisements may convince people that the brand being advertised is actually the best quality product , when in fact it is not .",
    "It is composed of not only seniors , but also university students .",
    "This argument is not only true now , it has always been .",
    "When facing such challenges , only those who are perseverant , determined , and always strive until the last minute , despite of the risks , can be successful .",
    "Successful people have gone through lots of hardship .",
    "Maybe doing what they already know how to do is better than to be annoyed with something new .",
    "if they are urged to understand the concept that is being passed on and to interact with the information , the learning process will take place in a completely different way .",
    "This person guides you through paradise and takes you to wonderful places .",
    "1 7-5 0 people were surveyed about being required to take all classes and having selective classes .",
    "I hope the things I learned will help me in the future .",
    "This test is very important to them .",
    "There are youths who acquire immense pleasure and self satisfaction from helping in the community .",
    "For these reasons , I have to get a high score on the TOEFL exam .",
    "We do n't usually study these subjects very deeply .",
    "A scene of violence can have an effect on them .",
    "There are very successful politicians that have never tried something new .",
    "This is prevented if a broad choice is given .",
    "There are many big streets in my town .",
    "It kept Anasazi from living in the American southwest with very high temperatures and caused droughts .",
    "However , people do n't know there and they do n't know how to do better or what they ca n't do .",
    "So if you want me to choose right now , I will choose ordinary milk instead of a special kind .",
    "The reason these problems occur is also because of the exam .",
    "Even after school , he has to participate in games , and other extra curricular activities , that are compulsory to attend .",
    "Also , sometimes , people may meet some new friends in the group they are traveling with .",
    "For instance we can consider that evolution exists .",
    "For example , the most famous inventor , Thomas Edison , was asked a question when he applied for a loan to a bank one more time for his experiments , which were failing .",
    "And it will put your mind into non-stop learning .",
    "I have several reasons that support my choice .",
    "As we have all known , when we were out , something we ca n't expect would happen , such as disease , an accident , or something else .",
];

/// Whether a sentence is from the error set or the clean (corrected) set.
#[derive(Clone, Copy, PartialEq)]
enum SentenceSource {
    Error,
    Clean,
}

fn lint_kind_to_severity(kind: LintKind) -> &'static str {
    match kind {
        LintKind::Spelling | LintKind::Typo => "error",
        LintKind::Grammar
        | LintKind::Agreement
        | LintKind::Punctuation
        | LintKind::Capitalization
        | LintKind::BoundaryError
        | LintKind::Malapropism
        | LintKind::Eggcorn
        | LintKind::Repetition => "warn",
        _ => "info",
    }
}

fn severity_to_level(kind: LintKind) -> u8 {
    match lint_kind_to_severity(kind) {
        "error" => 2,
        "warn" => 1,
        _ => 0,
    }
}

/// Two-layer labeling: sentence source (error vs clean) × lint properties.
fn label_lint(
    kind: LintKind,
    span_start: usize,
    span_end: usize,
    text_len: usize,
    flagged: &str,
    n_suggestions: usize,
    source: SentenceSource,
) -> f32 {
    let span_len = span_end.saturating_sub(span_start);

    // Universal suppression: whitespace/punct-only flagged text
    if !flagged.is_empty()
        && flagged
            .chars()
            .all(|c| c.is_whitespace() || c.is_ascii_punctuation())
    {
        return 0.0;
    }

    // Universal suppression: span covers >40% of text
    if text_len > 0 && (span_len as f32 / text_len as f32) > 0.4 {
        return 0.0;
    }

    match source {
        SentenceSource::Error => label_error_lint(kind, n_suggestions),
        SentenceSource::Clean => label_clean_lint(kind, n_suggestions),
    }
}

/// Labels for lints from ERROR sentences (real mistakes — lints are expected).
fn label_error_lint(kind: LintKind, n_suggestions: usize) -> f32 {
    // No suggestions = low confidence
    if n_suggestions == 0 {
        return 0.2;
    }

    match kind {
        // Spelling/Typo with suggestions → highest value
        LintKind::Spelling | LintKind::Typo => 1.0,
        // Grammar/Agreement/Malapropism/Eggcorn with suggestions → high value
        LintKind::Grammar
        | LintKind::Agreement
        | LintKind::Malapropism
        | LintKind::Eggcorn
        | LintKind::Repetition => 0.9,
        // Capitalization/Punctuation/BoundaryError with suggestions → medium-high
        LintKind::Capitalization | LintKind::Punctuation | LintKind::BoundaryError => 0.7,
        // Style/Redundancy/WordChoice/Enhancement → medium (less critical)
        LintKind::Style
        | LintKind::Redundancy
        | LintKind::WordChoice
        | LintKind::Enhancement
        | LintKind::Readability => 0.5,
        // Everything else with suggestions
        _ => 0.5,
    }
}

/// Labels for lints from CLEAN sentences (already corrected — lints are suspect).
fn label_clean_lint(kind: LintKind, n_suggestions: usize) -> f32 {
    // No suggestions on clean text = definitely suppress
    if n_suggestions == 0 {
        return 0.0;
    }

    match kind {
        // Spelling on correct text = false positive
        LintKind::Spelling | LintKind::Typo => 0.05,
        // Grammar/warning-level on corrected text = likely noise
        LintKind::Grammar
        | LintKind::Agreement
        | LintKind::Malapropism
        | LintKind::Eggcorn
        | LintKind::Capitalization
        | LintKind::Punctuation
        | LintKind::BoundaryError
        | LintKind::Repetition => 0.15,
        // Style/info-level on corrected text = low value
        LintKind::Style
        | LintKind::Redundancy
        | LintKind::WordChoice
        | LintKind::Enhancement
        | LintKind::Readability => 0.1,
        // Everything else on clean text
        _ => 0.1,
    }
}

fn suggestion_to_string(suggestion: &Suggestion, _source: &[char]) -> Option<String> {
    match suggestion {
        Suggestion::ReplaceWith(chars) => Some(chars.iter().collect()),
        Suggestion::InsertAfter(chars) => Some(chars.iter().collect()),
        Suggestion::Remove => Some(String::new()),
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Simple deterministic shuffle using a linear congruential generator.
fn shuffle_dataset<T>(dataset: &mut Vec<T>, seed: u64) {
    let n = dataset.len();
    if n <= 1 {
        return;
    }
    let mut rng = seed;
    for i in (1..n).rev() {
        // LCG step
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = (rng >> 33) as usize % (i + 1);
        dataset.swap(i, j);
    }
}

fn main() {
    println!("=== Lint Scorer Training (JFLEG Dataset) ===\n");

    let dictionary = FstDictionary::curated();
    let mut lint_group = LintGroup::new_curated(dictionary, Dialect::American);

    // Collect training examples: (features, label, description)
    let mut dataset: Vec<([f32; FEATURE_DIM], f32, String)> = Vec::new();
    let mut kind_counts: HashMap<String, (usize, usize)> = HashMap::new(); // (from_error, from_clean)

    // Process error sentences
    let error_count = collect_examples(
        ERROR_SENTENCES,
        SentenceSource::Error,
        &mut lint_group,
        &mut dataset,
        &mut kind_counts,
    );

    // Process clean sentences
    let clean_count = collect_examples(
        CLEAN_SENTENCES,
        SentenceSource::Clean,
        &mut lint_group,
        &mut dataset,
        &mut kind_counts,
    );

    // --- Dataset statistics ---
    println!("=== Dataset Statistics ===");
    println!(
        "Sentences: {} error + {} clean = {} total",
        ERROR_SENTENCES.len(),
        CLEAN_SENTENCES.len(),
        ERROR_SENTENCES.len() + CLEAN_SENTENCES.len()
    );
    println!(
        "Lint examples: {} from errors + {} from clean = {} total",
        error_count,
        clean_count,
        dataset.len()
    );

    let pos = dataset.iter().filter(|(_, y, _)| *y > 0.5).count();
    let neg = dataset.len() - pos;
    println!(
        "Label split: {} positive (>{:.0}%), {} negative (<={:.0}%)",
        pos,
        100.0 * pos as f32 / dataset.len() as f32,
        neg,
        100.0 * neg as f32 / dataset.len() as f32
    );

    println!("\nPer-LintKind counts (error_src / clean_src):");
    let mut kinds: Vec<_> = kind_counts.iter().collect();
    kinds.sort_by_key(|(k, _)| (*k).clone());
    for (kind, (from_err, from_cln)) in &kinds {
        println!("  {:20} {:>4} / {:>4}", kind, from_err, from_cln);
    }
    println!();

    if dataset.is_empty() {
        eprintln!("ERROR: No training examples generated. Check Harper linting.");
        std::process::exit(1);
    }

    // --- Class-weighted loss (inverse-frequency balancing) ---
    let pos_count = pos.max(1) as f32;
    let neg_count = neg.max(1) as f32;
    let total = pos_count + neg_count;
    let pos_weight = total / (2.0 * pos_count);
    let neg_weight = total / (2.0 * neg_count);
    println!(
        "Class weights: positive={:.3}, negative={:.3} (inverse-frequency)\n",
        pos_weight, neg_weight
    );

    // --- MLP Training: 64 -> 32 (ReLU) -> 1 (sigmoid) ---
    // Xavier initialization with deterministic LCG seed
    let mut rng_state: u64 = 42;
    let scale_w1 = (2.0 / (FEATURE_DIM + LINT_HIDDEN_DIM) as f32).sqrt();
    let scale_w2 = (2.0 / (LINT_HIDDEN_DIM + 1) as f32).sqrt();

    let mut w1 = vec![0.0f32; FEATURE_DIM * LINT_HIDDEN_DIM];
    for v in w1.iter_mut() {
        *v = lcg_normal(&mut rng_state) * scale_w1;
    }
    let mut b1 = vec![0.0f32; LINT_HIDDEN_DIM];
    let mut w2 = vec![0.0f32; LINT_HIDDEN_DIM];
    for v in w2.iter_mut() {
        *v = lcg_normal(&mut rng_state) * scale_w2;
    }
    let mut b2 = 0.0f32;

    let n = dataset.len() as f32;
    let mut loss_history: Vec<(usize, f32, f32)> = Vec::with_capacity(EPOCHS);

    for epoch in 0..EPOCHS {
        let lr = INITIAL_LR / (1.0 + epoch as f32 / 100.0);
        shuffle_dataset(&mut dataset, 42 + epoch as u64);
        let mut total_loss = 0.0f32;

        for (features, label, _desc) in &dataset {
            // Forward pass
            let mut hidden = vec![0.0f32; LINT_HIDDEN_DIM];
            for h in 0..LINT_HIDDEN_DIM {
                let mut sum = b1[h];
                for i in 0..FEATURE_DIM {
                    sum += w1[h * FEATURE_DIM + i] * features[i];
                }
                hidden[h] = sum.max(0.0); // ReLU
            }

            let mut out = b2;
            for h in 0..LINT_HIDDEN_DIM {
                out += w2[h] * hidden[h];
            }
            let pred = sigmoid(out);
            let error = pred - label;
            let sample_weight = if *label > 0.5 { pos_weight } else { neg_weight };

            // Backprop through output layer (with gradient clipping)
            let d_out = (sample_weight * error).clamp(-5.0, 5.0);
            for h in 0..LINT_HIDDEN_DIM {
                w2[h] -= lr * (d_out * hidden[h] + LAMBDA * w2[h]);
            }
            b2 -= lr * d_out;

            // Backprop through hidden layer (ReLU derivative)
            for h in 0..LINT_HIDDEN_DIM {
                if hidden[h] > 0.0 {
                    let d_hidden = (d_out * w2[h]).clamp(-5.0, 5.0);
                    for i in 0..FEATURE_DIM {
                        w1[h * FEATURE_DIM + i] -=
                            lr * (d_hidden * features[i] + LAMBDA * w1[h * FEATURE_DIM + i]);
                    }
                    b1[h] -= lr * d_hidden;
                }
            }

            let p = pred.clamp(1e-7, 1.0 - 1e-7);
            total_loss += sample_weight * -(label * p.ln() + (1.0 - label) * (1.0 - p).ln());
        }

        let avg_loss = total_loss / n;
        loss_history.push((epoch, avg_loss, lr));
        if epoch % 50 == 0 || epoch == EPOCHS - 1 {
            println!("Epoch {:>3}: loss = {:.4}, lr = {:.5}", epoch, avg_loss, lr);
        }
    }

    println!("\n=== Loss Curve (ASCII) ===");
    let loss_values: Vec<f32> = loss_history.iter().map(|(_, loss, _)| *loss).collect();
    print_line_chart("Train Loss", &loss_values, 60, 10);

    // --- Final accuracy (using MLP forward pass) ---
    let mut correct = 0;
    let mut scored: Vec<(f32, f32, &str)> = Vec::new();
    for (features, label, desc) in &dataset {
        let pred = mlp_forward(features, &w1, &b1, &w2, b2, FEATURE_DIM, LINT_HIDDEN_DIM);
        let predicted_class: f32 = if pred > 0.5 { 1.0 } else { 0.0 };
        let actual_class: f32 = if *label > 0.5 { 1.0 } else { 0.0 };
        if (predicted_class - actual_class).abs() < 0.01 {
            correct += 1;
        }
        scored.push((pred, *label, desc.as_str()));
    }
    let accuracy = correct as f32 / dataset.len() as f32;
    println!(
        "\nFinal accuracy: {:.1}% ({}/{})",
        accuracy * 100.0, correct, dataset.len()
    );

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    println!("\n=== Top 5 Highest Scored Examples ===");
    for (pred, label, desc) in scored.iter().take(5) {
        println!("  pred={:.3} label={:.2} | {}", pred, label, desc);
    }

    println!("\n=== Top 5 Lowest Scored Examples ===");
    for (pred, label, desc) in scored.iter().rev().take(5) {
        println!("  pred={:.3} label={:.2} | {}", pred, label, desc);
    }

    let (best_threshold, best_f1) = find_best_f1_threshold(&scored);
    println!(
        "\nBest F1 threshold on train set: {:.2} (F1={:.3})",
        best_threshold, best_f1
    );

    if let Err(err) = write_training_artifacts(&loss_history, &scored, GRAPH_BINS) {
        eprintln!("Warning: failed to write training artifacts: {}", err);
    } else {
        println!("Training artifacts: /training_artifacts/*.csv");
    }

    // --- Write model_weights.bin (v2 MLP format) ---
    let out_path = concat!(env!("CARGO_MANIFEST_DIR"), "/model_weights.bin");
    let mut file = fs::File::create(out_path).expect("Failed to create model_weights.bin");

    // v2 header
    file.write_all(&2u32.to_le_bytes()).expect("write version");
    file.write_all(&(FEATURE_DIM as u32).to_le_bytes()).expect("write input_dim");
    file.write_all(&(LINT_HIDDEN_DIM as u32).to_le_bytes()).expect("write hidden_dim");
    file.write_all(&1u32.to_le_bytes()).expect("write output_dim");

    // W1 (FEATURE_DIM * LINT_HIDDEN_DIM)
    for &v in &w1 {
        file.write_all(&v.to_le_bytes()).expect("write w1");
    }
    // b1 (LINT_HIDDEN_DIM)
    for &v in &b1 {
        file.write_all(&v.to_le_bytes()).expect("write b1");
    }
    // W2 (LINT_HIDDEN_DIM)
    for &v in &w2 {
        file.write_all(&v.to_le_bytes()).expect("write w2");
    }
    // b2
    file.write_all(&b2.to_le_bytes()).expect("write b2");

    let expected_size = 16 + (FEATURE_DIM * LINT_HIDDEN_DIM + LINT_HIDDEN_DIM + LINT_HIDDEN_DIM + 1) * 4;
    println!("\nWrote MLP weights to: {}", out_path);
    println!("File size: {} bytes (v2 MLP format)", expected_size);

    if let Err(err) = train_rewrite_ranker() {
        eprintln!("Warning: rewrite ranker training failed: {}", err);
    }
}

fn compute_min_suggestion_len_delta(flagged: &str, suggestions: &[String]) -> usize {
    if suggestions.is_empty() {
        return 0;
    }
    let flagged_len = flagged.chars().count();
    suggestions
        .iter()
        .map(|s| s.chars().count().abs_diff(flagged_len))
        .min()
        .unwrap_or(0)
}

fn print_line_chart(title: &str, values: &[f32], width: usize, height: usize) {
    if values.is_empty() || width == 0 || height == 0 {
        return;
    }
    let min_v = values.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_v = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let range = (max_v - min_v).max(1e-9);
    let n = values.len();

    let mut samples = Vec::with_capacity(width);
    for x in 0..width {
        let idx = if width <= 1 {
            0
        } else {
            x * (n - 1) / (width - 1)
        };
        samples.push((values[idx] - min_v) / range);
    }

    println!("{} (min={:.4}, max={:.4})", title, min_v, max_v);
    for row in (0..height).rev() {
        let y = row as f32 / (height.saturating_sub(1).max(1) as f32);
        print!("|");
        for s in &samples {
            if *s >= y {
                print!("#");
            } else {
                print!(" ");
            }
        }
        println!("|");
    }
}

fn print_dual_histogram(title: &str, positives: &[f32], negatives: &[f32], bins: usize) {
    if bins == 0 {
        return;
    }
    let mut pos_counts = vec![0usize; bins];
    let mut neg_counts = vec![0usize; bins];

    for &v in positives {
        let idx = ((v.clamp(0.0, 0.999_999) * bins as f32) as usize).min(bins - 1);
        pos_counts[idx] += 1;
    }
    for &v in negatives {
        let idx = ((v.clamp(0.0, 0.999_999) * bins as f32) as usize).min(bins - 1);
        neg_counts[idx] += 1;
    }

    let max_count = pos_counts
        .iter()
        .chain(neg_counts.iter())
        .cloned()
        .max()
        .unwrap_or(1)
        .max(1);
    let bar_width = 18usize;
    println!("{}", title);
    println!("bin        pos (+)                 neg (-)");
    for i in 0..bins {
        let lo = i as f32 / bins as f32;
        let hi = (i + 1) as f32 / bins as f32;
        let pos_len = pos_counts[i] * bar_width / max_count;
        let neg_len = neg_counts[i] * bar_width / max_count;
        println!(
            "{:>4.2}-{:<4.2} {:<18} ({:>3})  {:<18} ({:>3})",
            lo,
            hi,
            "+".repeat(pos_len),
            pos_counts[i],
            "-".repeat(neg_len),
            neg_counts[i]
        );
    }
}

fn print_calibration_chart(scored: &[(f32, f32, &str)], bins: usize) {
    if bins == 0 || scored.is_empty() {
        return;
    }
    let mut bucket_sum_pred = vec![0.0f32; bins];
    let mut bucket_sum_label = vec![0.0f32; bins];
    let mut bucket_count = vec![0usize; bins];

    for (pred, label, _) in scored {
        let idx = ((pred.clamp(0.0, 0.999_999) * bins as f32) as usize).min(bins - 1);
        bucket_sum_pred[idx] += *pred;
        bucket_sum_label[idx] += *label;
        bucket_count[idx] += 1;
    }

    println!("bin        avg_pred            avg_label           n");
    for i in 0..bins {
        let lo = i as f32 / bins as f32;
        let hi = (i + 1) as f32 / bins as f32;
        if bucket_count[i] == 0 {
            println!("{:>4.2}-{:<4.2} {:<18} {:<18} {:>3}", lo, hi, "", "", 0);
            continue;
        }
        let avg_pred = bucket_sum_pred[i] / bucket_count[i] as f32;
        let avg_label = bucket_sum_label[i] / bucket_count[i] as f32;
        let pred_bar = "=".repeat((avg_pred * 16.0).round() as usize);
        let label_bar = "#".repeat((avg_label * 16.0).round() as usize);
        println!(
            "{:>4.2}-{:<4.2} {:<18} {:<18} {:>3}",
            lo, hi, pred_bar, label_bar, bucket_count[i]
        );
    }
}

fn find_best_f1_threshold(scored: &[(f32, f32, &str)]) -> (f32, f32) {
    let mut best_t = 0.5f32;
    let mut best_f1 = 0.0f32;
    for step in 1..100 {
        let t = step as f32 / 100.0;
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_ = 0usize;
        for (pred, label, _) in scored {
            let p = *pred >= t;
            let y = *label > 0.5;
            match (p, y) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_ += 1,
                (false, false) => {}
            }
        }
        let precision = tp as f32 / (tp + fp).max(1) as f32;
        let recall = tp as f32 / (tp + fn_).max(1) as f32;
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        if f1 > best_f1 {
            best_f1 = f1;
            best_t = t;
        }
    }
    (best_t, best_f1)
}

fn write_training_artifacts(
    loss_history: &[(usize, f32, f32)],
    scored: &[(f32, f32, &str)],
    bins: usize,
) -> std::io::Result<()> {
    let artifacts_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/training_artifacts");
    fs::create_dir_all(artifacts_dir)?;

    let mut loss_csv = String::from("epoch,loss,lr\n");
    for (epoch, loss, lr) in loss_history {
        loss_csv.push_str(&format!("{},{:.8},{:.8}\n", epoch, loss, lr));
    }
    fs::write(format!("{}/loss_curve.csv", artifacts_dir), loss_csv)?;

    let mut pred_csv = String::from("pred,label,desc\n");
    for (pred, label, desc) in scored {
        let escaped = desc.replace('\"', "\"\"");
        pred_csv.push_str(&format!("{:.8},{:.8},\"{}\"\n", pred, label, escaped));
    }
    fs::write(format!("{}/scored_examples.csv", artifacts_dir), pred_csv)?;

    let mut bucket_sum_pred = vec![0.0f32; bins];
    let mut bucket_sum_label = vec![0.0f32; bins];
    let mut bucket_count = vec![0usize; bins];
    for (pred, label, _) in scored {
        let idx = ((pred.clamp(0.0, 0.999_999) * bins as f32) as usize).min(bins - 1);
        bucket_sum_pred[idx] += *pred;
        bucket_sum_label[idx] += *label;
        bucket_count[idx] += 1;
    }
    let mut calib_csv = String::from("bin_start,bin_end,count,avg_pred,avg_label\n");
    for i in 0..bins {
        let lo = i as f32 / bins as f32;
        let hi = (i + 1) as f32 / bins as f32;
        if bucket_count[i] == 0 {
            calib_csv.push_str(&format!("{:.2},{:.2},0,0.0,0.0\n", lo, hi));
        } else {
            calib_csv.push_str(&format!(
                "{:.2},{:.2},{},{:.8},{:.8}\n",
                lo,
                hi,
                bucket_count[i],
                bucket_sum_pred[i] / bucket_count[i] as f32,
                bucket_sum_label[i] / bucket_count[i] as f32
            ));
        }
    }
    fs::write(format!("{}/calibration.csv", artifacts_dir), calib_csv)?;
    Ok(())
}

#[derive(Clone)]
struct RewriteSample {
    features: [f32; REWRITE_FEATURE_DIM],
    label: f32,
    desc: String,
    rule_id: String,
}

fn train_rewrite_ranker() -> std::io::Result<()> {
    println!("\n=== Rewrite Ranker Training ===");

    let mut dataset: Vec<RewriteSample> = Vec::new();
    for &sentence in ERROR_SENTENCES
        .iter()
        .chain(CLEAN_SENTENCES.iter())
        .chain(REWRITE_SYNTHETIC_SENTENCES.iter())
    {
        let chars: Vec<char> = sentence.chars().collect();
        let candidates = generate_rewrite_candidates(sentence, 20);
        for candidate in candidates {
            if candidate.end_char > chars.len() || candidate.start_char >= candidate.end_char {
                continue;
            }
            let original: String = chars[candidate.start_char..candidate.end_char]
                .iter()
                .collect();
            if !passes_semantic_guardrails(&original, &candidate.replacement) {
                continue;
            }
            if original.eq_ignore_ascii_case(&candidate.replacement) {
                continue;
            }

            dataset.push(RewriteSample {
                features: featurize_rewrite(
                    &original,
                    &candidate.replacement,
                    &candidate.rule_id,
                    candidate.base_priority,
                ),
                label: candidate.label_hint,
                desc: format!(
                    "pos {}: {} -> {}",
                    candidate.rule_id, original, candidate.replacement
                ),
                rule_id: candidate.rule_id.clone(),
            });

            dataset.push(RewriteSample {
                features: featurize_rewrite(&original, &original, &candidate.rule_id, 0.0),
                label: 0.0,
                desc: format!("neg noop {}: {}", candidate.rule_id, original),
                rule_id: candidate.rule_id.clone(),
            });

            let noisy = derive_negative_rewrite(&candidate.replacement);
            dataset.push(RewriteSample {
                features: featurize_rewrite(
                    &original,
                    &noisy,
                    &candidate.rule_id,
                    candidate.base_priority * 0.25,
                ),
                label: if passes_semantic_guardrails(&original, &noisy) { 0.18 } else { 0.04 },
                desc: format!("neg noisy {}: {} -> {}", candidate.rule_id, original, noisy),
                rule_id: candidate.rule_id.clone(),
            });

            for awkward in derive_hard_negative_rewrites(&original, &candidate.replacement) {
                if awkward.eq_ignore_ascii_case(&candidate.replacement)
                    || awkward.eq_ignore_ascii_case(&original)
                {
                    continue;
                }
                let awkward_label = if passes_semantic_guardrails(&original, &awkward) {
                    0.12
                } else {
                    0.02
                };
                dataset.push(RewriteSample {
                    features: featurize_rewrite(
                        &original,
                        &awkward,
                        &candidate.rule_id,
                        candidate.base_priority * 0.2,
                    ),
                    label: awkward_label,
                    desc: format!("neg awkward {}: {} -> {}", candidate.rule_id, original, awkward),
                    rule_id: candidate.rule_id.clone(),
                });
            }
        }
    }

    println!("Rewrite training examples: {}", dataset.len());
    if dataset.is_empty() {
        let out_path = concat!(env!("CARGO_MANIFEST_DIR"), "/rewrite_weights.bin");
        let mut file = fs::File::create(out_path)?;
        let mut default_weights = [0.0f32; REWRITE_FEATURE_DIM];
        default_weights[4] = 1.0; // base priority
        default_weights[8] = 0.7; // fluency delta
        default_weights[9] = 0.9; // grammar fix delta
        default_weights[10] = 1.0; // entity preservation
        default_weights[11] = 0.8; // conservative edit score
        for &w in &default_weights {
            file.write_all(&w.to_le_bytes())?;
        }
        file.write_all(&0.0f32.to_le_bytes())?;
        println!("No rewrite samples found; wrote fallback rewrite weights.");
        return Ok(());
    }

    let mut train_set = Vec::new();
    let mut val_set = Vec::new();
    for sample in dataset {
        if stable_hash(&sample.desc) % 5 == 0 {
            val_set.push(sample);
        } else {
            train_set.push(sample);
        }
    }
    if val_set.is_empty() {
        if let Some(item) = train_set.pop() {
            val_set.push(item);
        }
    }
    if train_set.is_empty() {
        if let Some(item) = val_set.pop() {
            train_set.push(item);
        }
    }
    println!("Rewrite split: {} train / {} val", train_set.len(), val_set.len());

    let pos = train_set.iter().filter(|s| s.label > 0.5).count();
    let neg = train_set.len().saturating_sub(pos);
    let pos_count = pos.max(1) as f32;
    let neg_count = neg.max(1) as f32;
    let total = pos_count + neg_count;
    let pos_weight = total / (2.0 * pos_count);
    let neg_weight = total / (2.0 * neg_count);

    // MLP training: 12 -> 8 (ReLU) -> 1 (sigmoid)
    let mut rng_state: u64 = 9001;
    let rw_scale_w1 = (2.0 / (REWRITE_FEATURE_DIM_CONST + REWRITE_HIDDEN_DIM) as f32).sqrt();
    let rw_scale_w2 = (2.0 / (REWRITE_HIDDEN_DIM + 1) as f32).sqrt();

    let mut rw_w1 = vec![0.0f32; REWRITE_FEATURE_DIM_CONST * REWRITE_HIDDEN_DIM];
    for v in rw_w1.iter_mut() {
        *v = lcg_normal(&mut rng_state) * rw_scale_w1;
    }
    let mut rw_b1 = vec![0.0f32; REWRITE_HIDDEN_DIM];
    let mut rw_w2 = vec![0.0f32; REWRITE_HIDDEN_DIM];
    for v in rw_w2.iter_mut() {
        *v = lcg_normal(&mut rng_state) * rw_scale_w2;
    }
    let mut rw_b2 = 0.0f32;
    let n = train_set.len().max(1) as f32;

    for epoch in 0..REWRITE_EPOCHS {
        let lr = REWRITE_INITIAL_LR / (1.0 + epoch as f32 / 120.0);
        shuffle_dataset(&mut train_set, 9001 + epoch as u64);
        let mut total_loss = 0.0f32;

        for sample in &train_set {
            // Forward
            let mut hidden = vec![0.0f32; REWRITE_HIDDEN_DIM];
            for h in 0..REWRITE_HIDDEN_DIM {
                let mut sum = rw_b1[h];
                for i in 0..REWRITE_FEATURE_DIM_CONST {
                    sum += rw_w1[h * REWRITE_FEATURE_DIM_CONST + i] * sample.features[i];
                }
                hidden[h] = sum.max(0.0);
            }
            let mut out = rw_b2;
            for h in 0..REWRITE_HIDDEN_DIM {
                out += rw_w2[h] * hidden[h];
            }
            let pred = sigmoid(out);
            let error = pred - sample.label;
            let sample_weight = if sample.label > 0.5 { pos_weight } else { neg_weight };

            // Backprop (with gradient clipping)
            let d_out = (sample_weight * error).clamp(-5.0, 5.0);
            for h in 0..REWRITE_HIDDEN_DIM {
                rw_w2[h] -= lr * (d_out * hidden[h] + REWRITE_LAMBDA * rw_w2[h]);
            }
            rw_b2 -= lr * d_out;

            for h in 0..REWRITE_HIDDEN_DIM {
                if hidden[h] > 0.0 {
                    let d_hidden = (d_out * rw_w2[h]).clamp(-5.0, 5.0);
                    for i in 0..REWRITE_FEATURE_DIM_CONST {
                        rw_w1[h * REWRITE_FEATURE_DIM_CONST + i] -= lr
                            * (d_hidden * sample.features[i]
                                + REWRITE_LAMBDA * rw_w1[h * REWRITE_FEATURE_DIM_CONST + i]);
                    }
                    rw_b1[h] -= lr * d_hidden;
                }
            }

            let p = pred.clamp(1e-7, 1.0 - 1e-7);
            total_loss +=
                sample_weight * -(sample.label * p.ln() + (1.0 - sample.label) * (1.0 - p).ln());
        }

        if epoch % 75 == 0 || epoch == REWRITE_EPOCHS - 1 {
            println!("Rewrite epoch {:>3}: loss={:.4}, lr={:.5}", epoch, total_loss / n, lr);
        }
    }

    let val_scored = score_rewrite_mlp(&val_set, &rw_w1, &rw_b1, &rw_w2, rw_b2);
    let (best_val_threshold, best_val_f1) = best_threshold_for_scored(&val_scored);
    println!("Rewrite best F1 threshold (val): {:.2} (F1={:.3})", best_val_threshold, best_val_f1);

    let mut rule_groups: HashMap<String, Vec<(f32, f32)>> = HashMap::new();
    for (pred, label, sample) in &val_scored {
        rule_groups.entry(sample.rule_id.clone()).or_default().push((*pred, *label));
    }
    let mut per_rule_thresholds: Vec<(String, f32, f32, usize)> = rule_groups
        .into_iter()
        .map(|(rule_id, rows)| {
            let has_pos = rows.iter().any(|(_, y)| *y > 0.5);
            let has_neg = rows.iter().any(|(_, y)| *y <= 0.5);
            let (thr, f1) = if has_pos && has_neg {
                best_threshold_for_pairs(&rows)
            } else {
                (best_val_threshold, best_val_f1)
            };
            (rule_id, thr, f1, rows.len())
        })
        .collect();
    per_rule_thresholds.sort_by(|a, b| a.0.cmp(&b.0));

    let scored_train = score_rewrite_mlp(&train_set, &rw_w1, &rw_b1, &rw_w2, rw_b2);
    let mut scored_all = Vec::new();
    scored_all.extend(scored_train);
    scored_all.extend(val_scored.clone());
    scored_all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for (pred, label, sample) in scored_all.iter().take(6) {
        println!("  rewrite pred={:.3} label={:.2} | {}", pred, label, sample.desc);
    }

    // Write rewrite_weights.bin (v2 MLP format)
    let out_path = concat!(env!("CARGO_MANIFEST_DIR"), "/rewrite_weights.bin");
    let mut file = fs::File::create(out_path)?;

    file.write_all(&2u32.to_le_bytes())?;
    file.write_all(&(REWRITE_FEATURE_DIM_CONST as u32).to_le_bytes())?;
    file.write_all(&(REWRITE_HIDDEN_DIM as u32).to_le_bytes())?;
    file.write_all(&1u32.to_le_bytes())?;

    for &v in &rw_w1 { file.write_all(&v.to_le_bytes())?; }
    for &v in &rw_b1 { file.write_all(&v.to_le_bytes())?; }
    for &v in &rw_w2 { file.write_all(&v.to_le_bytes())?; }
    file.write_all(&rw_b2.to_le_bytes())?;

    let rw_expected = 16 + (REWRITE_FEATURE_DIM_CONST * REWRITE_HIDDEN_DIM + REWRITE_HIDDEN_DIM + REWRITE_HIDDEN_DIM + 1) * 4;
    println!(
        "Wrote rewrite MLP weights to: {} ({} bytes)",
        out_path,
        rw_expected
    );

    let artifacts_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/training_artifacts");
    fs::create_dir_all(artifacts_dir)?;

    let mut scored_csv = String::from("split,pred,label,rule_id,desc\n");
    for (pred, label, sample) in score_rewrite_mlp(&train_set, &rw_w1, &rw_b1, &rw_w2, rw_b2) {
        let escaped = sample.desc.replace('\"', "\"\"");
        scored_csv.push_str(&format!(
            "train,{:.8},{:.8},\"{}\",\"{}\"\n",
            pred, label, sample.rule_id, escaped
        ));
    }
    for (pred, label, sample) in score_rewrite_mlp(&val_set, &rw_w1, &rw_b1, &rw_w2, rw_b2) {
        let escaped = sample.desc.replace('\"', "\"\"");
        scored_csv.push_str(&format!(
            "val,{:.8},{:.8},\"{}\",\"{}\"\n",
            pred, label, sample.rule_id, escaped
        ));
    }
    fs::write(
        format!("{}/rewrite_scored_examples.csv", artifacts_dir),
        scored_csv,
    )?;

    let mut thr_csv = String::from("rule_id,best_threshold,best_f1,val_count\n");
    for (rule_id, thr, f1, count) in per_rule_thresholds {
        thr_csv.push_str(&format!("{},{:.4},{:.4},{}\n", rule_id, thr, f1, count));
    }
    fs::write(format!("{}/rewrite_thresholds.csv", artifacts_dir), thr_csv)?;

    Ok(())
}

fn stable_hash(s: &str) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn score_rewrite_mlp<'a>(
    samples: &'a [RewriteSample],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: f32,
) -> Vec<(f32, f32, &'a RewriteSample)> {
    samples
        .iter()
        .map(|sample| {
            let mut hidden = vec![0.0f32; REWRITE_HIDDEN_DIM];
            for h in 0..REWRITE_HIDDEN_DIM {
                let mut sum = b1[h];
                for i in 0..REWRITE_FEATURE_DIM_CONST {
                    sum += w1[h * REWRITE_FEATURE_DIM_CONST + i] * sample.features[i];
                }
                hidden[h] = sum.max(0.0);
            }
            let mut out = b2;
            for h in 0..REWRITE_HIDDEN_DIM {
                out += w2[h] * hidden[h];
            }
            (sigmoid(out), sample.label, sample)
        })
        .collect()
}

fn best_threshold_for_scored(scored: &[(f32, f32, &RewriteSample)]) -> (f32, f32) {
    let pairs: Vec<(f32, f32)> = scored.iter().map(|(p, y, _)| (*p, *y)).collect();
    best_threshold_for_pairs(&pairs)
}

fn best_threshold_for_pairs(scored: &[(f32, f32)]) -> (f32, f32) {
    let mut best_t = 0.55f32;
    let mut best_f1 = 0.0f32;
    for step in 20..95 {
        let t = step as f32 / 100.0;
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_ = 0usize;
        for (pred, label) in scored {
            let p = *pred >= t;
            let y = *label > 0.5;
            match (p, y) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_ += 1,
                (false, false) => {}
            }
        }
        let precision = tp as f32 / (tp + fp).max(1) as f32;
        let recall = tp as f32 / (tp + fn_).max(1) as f32;
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        if f1 > best_f1 {
            best_f1 = f1;
            best_t = t;
        }
    }
    (best_t, best_f1)
}

/// Process a set of sentences with a given source label, collecting lint examples.
fn collect_examples(
    sentences: &[&str],
    source: SentenceSource,
    lint_group: &mut LintGroup,
    dataset: &mut Vec<([f32; FEATURE_DIM], f32, String)>,
    kind_counts: &mut HashMap<String, (usize, usize)>,
) -> usize {
    let mut count = 0;
    let source_tag = match source {
        SentenceSource::Error => "[error]",
        SentenceSource::Clean => "[clean]",
    };

    for &sentence in sentences {
        let doc = Document::new_plain_english_curated(sentence);
        let source_chars: Vec<char> = sentence.chars().collect();
        let text_len = source_chars.len();

        let mut lints = lint_group.lint(&doc);
        remove_overlaps(&mut lints);

        for lint in &lints {
            let span_start = lint.span.start;
            let span_end = lint.span.end;

            let flagged: String = source_chars
                .get(span_start..span_end)
                .map(|s| s.iter().collect())
                .unwrap_or_default();

            let rule_id = format!("{:?}", lint.lint_kind);
            let sev_level = severity_to_level(lint.lint_kind);

            let suggestions: Vec<String> = lint
                .suggestions
                .iter()
                .filter_map(|s| suggestion_to_string(s, &source_chars))
                .take(3)
                .collect();
            let min_suggestion_len_delta =
                compute_min_suggestion_len_delta(&flagged, &suggestions);

            let features = featurize(
                &rule_id,
                span_start,
                span_end,
                text_len,
                &flagged,
                suggestions.len(),
                min_suggestion_len_delta,
                sev_level,
                sentence,
                suggestions.first().map(|s| s.as_str()),
            );

            let label = label_lint(
                lint.lint_kind,
                span_start,
                span_end,
                text_len,
                &flagged,
                suggestions.len(),
                source,
            );

            let desc = format!(
                "{:?} {} | \"{}\" | {} suggestions",
                lint.lint_kind,
                source_tag,
                if flagged.len() > 30 {
                    format!("{}...", &flagged[..27])
                } else {
                    flagged.clone()
                },
                suggestions.len()
            );

            // Track per-kind counts
            let kind_key = format!("{:?}", lint.lint_kind);
            let entry = kind_counts.entry(kind_key).or_insert((0, 0));
            match source {
                SentenceSource::Error => entry.0 += 1,
                SentenceSource::Clean => entry.1 += 1,
            }

            dataset.push((features, label, desc));
            count += 1;
        }
    }
    count
}

/// MLP forward pass helper for scoring during training.
fn mlp_forward(
    features: &[f32; FEATURE_DIM],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: f32,
    input_dim: usize,
    hidden_dim: usize,
) -> f32 {
    let mut hidden = vec![0.0f32; hidden_dim];
    for h in 0..hidden_dim {
        let mut sum = b1[h];
        for i in 0..input_dim {
            sum += w1[h * input_dim + i] * features[i];
        }
        hidden[h] = sum.max(0.0); // ReLU
    }
    let mut out = b2;
    for h in 0..hidden_dim {
        out += w2[h] * hidden[h];
    }
    sigmoid(out)
}

/// Deterministic LCG-based pseudo-normal random number generator.
fn lcg_normal(state: &mut u64) -> f32 {
    // Box-Muller approximation using LCG
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u1 = (*state >> 33) as f32 / (1u64 << 31) as f32;
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u2 = (*state >> 33) as f32 / (1u64 << 31) as f32;
    let u1 = u1.max(1e-7);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}
