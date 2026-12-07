// All page text. Cite with {{key}} or {{key1,key2}}; keys are in `refs` at the bottom. Each citation links to arXiv.
window.PAPER_SITE = {
  meta: {
    title: "Live Imitation: Robot Learning in Minutes",
    description:
      "Live imitation trains a robot policy from random weights while the operator intervenes and deploys the latest weights at every policy query. Across nine real-world bimanual tasks, with optional RL, it reaches 88 to 100% success on seven tasks in 17 to 40 minutes from robot power-on, and 63 to 69% on the two hardest tasks within an hour.",
    ogImage: "https://aneeshers.github.io/live-imitation/assets/og_image.jpg",
  },
  // font picker at the top of the page, for choosing the site font with co-authors (the first one is the default)
  fonts: [
    { name: "Inter", stack: '"Inter", "Helvetica Neue", Arial, sans-serif' },
    { name: "IBM Plex Sans", stack: '"IBM Plex Sans", "Helvetica Neue", Arial, sans-serif' },
    { name: "Helvetica", stack: '"Helvetica Neue", Helvetica, Arial, sans-serif' },
    { name: "Source Serif", stack: '"Source Serif 4", Georgia, serif' },
    { name: "EB Garamond", stack: '"EB Garamond", Garamond, serif' },
    { name: "Palatino", stack: '"Pagella", "Palatino Linotype", Palatino, serif' },
  ],
  paper: {
    titleLead: "Live Imitation:",
    titleRest: "Robot Learning in Minutes",
    authors: [
      { name: "Aneesh Muppidi", href: "https://aneeshers.github.io" },
      { name: "Lars Ankile", href: "https://ankile.com" },
      { name: "John Hua Yao", href: "https://johnyao93.github.io" },
      { name: "Ajay Sridhar", href: "https://ajaysridhar.com" },
      { name: "Ji Woong Kim", href: "https://jwbkim.github.io" },
      { name: "Chelsea Finn", href: "https://ai.stanford.edu/~cbfinn/" },
    ],
    affiliations: [
      { name: "Stanford University", logo: "assets/icons/stanford_logo.svg" },
      { name: "IRIS Lab", logo: "assets/icons/iris_logo_horizontal.png", href: "https://irislab.stanford.edu", wordmark: true },
    ],
    links: [
      { label: "Paper", href: "assets/live_imitation.pdf", icon: "assets/icons/pdf.png" },
      { label: "Code", href: "https://github.com/Aneeshers/live-imitation", icon: "assets/icons/github.png" },
      { label: "Tutorial", href: "https://github.com/Aneeshers/live-imitation/blob/master/docs/TUTORIAL.md", icon: "assets/icons/book.svg" },
      { label: "Video", href: "#minutes", icon: "assets/icons/video.svg" },
    ],
  },
  intro: {
    question: "What is the fastest way to turn on a robot and learn a high-success policy?",
    power: { src: "assets/video/hero_power.mp4", poster: "assets/video/hero_power.jpg", end: "assets/video/hero_power_end.jpg", audio: "assets/video/hero_power.m4a", label: "Turn on robot" },
    line: { label: "wall-clock time", minutes: 17 },
    result: { src: "assets/video/hero_match.mp4", poster: "assets/video/hero_match.jpg", audio: "assets/video/hero_match.m4a", label: "Policy trains to 88% success" },
  },
  sections: [
    {
      id: "today",
      title: "",
      blocks: [
        { type: "headline", html: "Today&rsquo;s methods optimize for <em>sample</em> efficiency, not <em>time</em> efficiency." },
        {
          type: "axisAnim",
          lead: "To extract as much learning as possible from each real-world sample, they add machinery",
          // kind says how each one costs wall-clock time: offline = a stage before online learning,
          // compute = more time per online sample, rounds = the robot waits while the policy retrains
          items: [
            ["offline demonstrations", "kelly2019hgdagger,ankile2026mulligan", "offline"],
            ["offline pretraining", "kelly2019hgdagger,ankile2026mulligan", "offline"],
            ["offline data for value learning", "ball2023rlpd,luo2025hilserl", "offline"],
            ["reward classifiers", "luo2025hilserl,dong2026expoft", "offline"],
            ["many gradient updates per sample", "chen2021redq,hiraoka2022droq", "compute"],
            ["ensembles of critics", "chen2021redq,ball2023rlpd", "compute"],
            ["joint imitation and RL objectives", "chen2025conrft,dong2026expoft", "compute"],
            ["retraining rounds", "ross2011dagger,kelly2019hgdagger", "rounds"],
          ],
          after: "Sample efficiency ignores the time spent training on each sample, and counting only online samples hides the cost of the offline stages.",
        },
        { type: "headline", html: "Learning a reliable policy still takes <strong class=\"red\"><em>hours or even days</em></strong>." },
      ],
    },
    {
      id: "minutes",
      title: "What if you could learn policies in minutes?",
      blocks: [
        { type: "headline", html: "Introducing <span class=\"hl-blue\">Live imitation</span>" },
        {
          type: "prose",
          paragraphs: [
            "<b>Live imitation</b> trains a policy from random weights while the operator intervenes, and deploys the latest weights at every policy query, even mid-episode. Its data rule is human-gated DAgger {{kelly2019hgdagger}}, and the policy is a diffusion policy {{chi2023diffusion}}. What is new is that it learns from scratch, with no offline stages, and that the policy learns from each intervention as quickly as possible.",
          ],
        },
        {
          type: "recipe",
          items: [
            ["Start at power-on", "The policy starts from random weights and an empty buffer, with no demonstrations, pretraining or reward classifier."],
            ["Intervene", "The operator first demonstrates by hand, then takes over whenever the policy goes wrong {{kelly2019hgdagger}}. Each episode enters the buffer as soon as it ends."],
            ["Train and deploy concurrently", "The learner trains on the operator&rsquo;s actions from successful episodes, and every policy query uses the newest weights, a median of 115 ms old (see our <a href=\"https://github.com/Aneeshers/live-imitation/blob/master/docs/KERNELS.md\" target=\"_blank\" rel=\"noopener\">custom kernel optimizations</a>)."],
          ],
        },
        { type: "reelLegend" },
        {
          type: "reel",
          reel: "bow",
          src: "assets/video/reel_bow_arrow.mp4",
          poster: "assets/video/reel_bow_arrow.jpg",
          headline: "Shoot an arrow with Live imitation",
          caption: "Episodes from one session at 7&times; speed, grouped into demonstrations, interventions and autonomous runs. The bar shows who controls the arms at each moment. Click it to jump.",
        },
        {
          type: "reel",
          reel: "match_ep",
          src: "assets/video/reel_match_episodes.mp4",
          poster: "assets/video/reel_match_episodes.jpg",
          headline: "Strike a match with Live imitation",
          caption: "Every episode of one session in order at 15&times; speed, with the resets and evals between online episodes cut.",
        },
      ],
    },
    {
      id: "how",
      title: "How did we reduce wall-clock time?",
      blocks: [
        { type: "step", n: 1, html: "First, we made batch-online interactive learning <em>fully online</em>." },
        {
          type: "prose",
          paragraphs: [
            "Interactive imitation usually alternates rounds of intervention collection under a fixed policy with rounds of retraining {{ross2011dagger,kelly2019hgdagger,ankile2026mulligan}}. The GPU idles while the robot collects, and the robot and operator wait while the GPU trains. Training concurrently with collection, as asynchronous RL does {{mnih2016a3c,kalashnikov2018qtopt}}, removes that idle time.",
          ],
        },
        { type: "anim", name: "online" },
        { type: "step", n: 2, html: "Fully online learning is also more <em>sample</em> efficient." },
        {
          type: "prose",
          paragraphs: [
            "Deploying updated weights throughout collection means each intervention corrects a policy that has already learned from the previous ones, so the operator stops correcting mistakes the policy has already learned to avoid. At matched sample counts, fully online learning reaches 100% on cutting paper and pouring wine, against 69% and 75% for retraining rounds, in half the wall-clock time.",
          ],
        },
        { type: "anim", name: "deploy" },
        {
          type: "figure",
          src: "assets/figures/fig3_why_live.svg",
          maxWidth: "820px",
          alt: "Offline, batch-online and fully online imitation at matched samples",
          caption: "Fully online imitation achieves higher success at matched sample counts and in half the wall-clock time of batch-online learning. Numbers inside the bars are wall-clock learning time.",
        },
        { type: "step", n: 3, html: "That still left an offline stage. We found we do not need it." },
        {
          type: "prose",
          paragraphs: [
            "On cutting paper, collecting 30 demonstrations and training on them takes an hour. A policy trained from random weights while the operator intervenes overtakes the pretrained policy within 10 minutes of online learning. One reason is that offline demonstrations dilute the later interventions in each training batch.",
          ],
        },
        { type: "anim", name: "collapse" },
        {
          type: "figure",
          src: "assets/figures/fig5_pretraining_row.svg",
          maxWidth: "820px",
          alt: "Online learning from random weights against online learning after offline training",
          caption: "The benefits of offline pretraining are short-lived on cutting paper.",
        },
      ],
    },
    {
      id: "rl",
      title: "Live imitation works well with real-world RL",
      blocks: [
        {
          type: "split",
          media: { src: "assets/video/needle_threading.mp4", poster: "assets/video/needle_threading.jpg" },
          html:
            "<p>Threading a needle needs corrections finer than an operator can reliably give by hand. Here, RL can be added on top to help.</p><p>Because the buffer already holds every demonstration, intervention and autonomous rollout since power-on, residual RL {{johannink2019residual,ankile2025resip,ankile2025resfit}} can start right there, on the frozen policy and that data. It needs no offline demonstrations, no offline-to-online sampling ratio and no reward classifier, which prior sample-efficient real-world RL from sparse rewards required {{ball2023rlpd,luo2024serl,luo2025hilserl,chen2025conrft,dong2026expoft}}.</p>",
        },
      ],
    },
    {
      id: "results",
      title: "Efficient in wall-clock time and in online time",
      blocks: [
        {
          type: "prose",
          paragraphs: [
            "We compare live imitation with Online HG-DAgger {{kelly2019hgdagger}}, EXPO-FT {{dong2026expoft}} and HIL-SERL {{luo2025hilserl}} on four tasks. Each baseline first collects 30 demonstrations, and trains a policy, a reward classifier or both, before online learning. Live imitation is its best variant on each task, with IDQL {{hansenestruch2023idql}} on taking a photo and residual RL on striking a match.",
          ],
        },
        { type: "resultsAnim", fallback: "assets/figures/fig6_results.svg" },
        {
          type: "prose",
          paragraphs: [
            "On all four tasks, live imitation reaches the best baseline&rsquo;s final success in 2.9 to 6.5 times less wall-clock time, and at the same online learning time it is 12 to 25 points above the best baseline.",
          ],
        },
        { type: "headline", small: true, html: "It does not trade samples for speed." },
        {
          type: "table",
          caption: "Online steps, including steps under operator control, at the first evaluation at or above each success level (lower is better). The 30 offline demonstrations each baseline collected first are not counted.",
          groups: [["Cut paper", 3], ["Pour wine", 3], ["Take a photo", 1], ["Strike a match", 2]],
          levels: ["50%", "75%", "100%", "50%", "75%", "100%", "50%", "50%", "75%"],
          rows: [
            ["Live imitation", ["0.8k", "2.8k", "3.7k", "8.0k", "8.0k", "8.0k", "10.7k&#8224;", "1.9k&#8225;", "3.1k&#8225;"]],
            ["Online HG-DAgger", ["1.0k", "3.1k", "&ndash;", "7.3k", "9.5k", "&ndash;", "13.4k", "1.3k", "4.9k"]],
            ["EXPO-FT", ["1.9k", "&ndash;", "&ndash;", "&ndash;", "&ndash;", "&ndash;", "&ndash;", "2.4k", "3.5k"]],
            ["HIL-SERL", ["&ndash;", "&ndash;", "&ndash;", "&ndash;", "&ndash;", "&ndash;", "&ndash;", "&ndash;", "&ndash;"]],
          ],
          best: [[0, 0], [0, 1], [0, 2], [1, 3], [0, 4], [0, 5], [0, 6], [1, 7], [0, 8]],
          note: "&#8224; with IDQL, &#8225; with residual RL, &ndash; never reached.",
        },
        {
          type: "figure",
          src: "assets/figures/fig10_more_tasks.svg",
          maxWidth: "820px",
          alt: "Live imitation against offline imitation with up to twice the samples",
          caption: "Doubling the number of offline samples does not close the gap with live imitation, even when each offline policy trains until its success stops improving.",
        },
      ],
    },
    {
      id: "tasks",
      title: "Seven tasks at 88&ndash;100% in 17&ndash;40 min",
      blocks: [
        {
          type: "taskGrid",
          items: [
            { name: "Cut paper", src: "assets/video/paper_cutting.mp4", result: "100% in 20 min", desc: "Slide a sheet under a paper slicer and cut it." },
            { name: "Strike a match", src: "assets/video/match_striking.mp4", result: "88% in 17 min", note: "with residual RL", desc: "Pick up a matchbox and strike a match until it lights." },
            { name: "Pour wine", src: "assets/video/wine_pouring.mp4", result: "100% in 22 min", desc: "Pick up a glass and a bottle and pour without spilling." },
            { name: "Shoot an arrow", src: "assets/video/bow_arrow.mp4", result: "100% in 40 min", desc: "Pick up a bow, draw the arrow back, and release it." },
            { name: "Crack an egg", src: "assets/video/egg_cracking.mp4", result: "88% in 40 min", desc: "Crack an egg into a bowl and put the shell in a second bowl." },
            { name: "Seal with wax", src: "assets/video/wax_sealing.mp4", result: "100% in 40 min", desc: "Drip wax onto an envelope, set the candle aside, press a stamp." },
            { name: "Pour coffee", src: "assets/video/coffee_pour.mp4", result: "100% in 40 min", desc: "Pour water from a kettle into a pour-over and return the kettle." },
          ],
        },
        { type: "headline", small: true, html: "The two hardest tasks reach 63&ndash;69% within an hour." },
        {
          type: "taskGrid",
          items: [
            { name: "Take a photo", src: "assets/video/take_photo.mp4", result: "69% in 50 min", note: "with IDQL", desc: "Turn on a camera, pick it up, take a picture, put it back." },
            { name: "Thread a needle", src: "assets/video/needle_threading.mp4", result: "63% in 60 min", note: "with residual RL", desc: "Pass a small needle through the eye of a bigger needle." },
          ],
        },
      ],
    },
    {
      id: "related",
      title: "Check out our related projects",
      blocks: [
        {
          type: "related",
          items: [
            { name: "Flash ALOHA", href: "https://johnyao93.github.io/flash-aloha/" },
            { name: "Real-time RL", href: "https://aneeshers.github.io/realtime-rl/" },
            { name: "Mulligan", href: "https://mulligan.page" },
          ],
        },
      ],
    },
    { id: "references", title: "References", blocks: [{ type: "references" }] },
  ],
  refs: {
    ross2011dagger: { a: "S. Ross, G. Gordon, J. A. Bagnell", t: "A reduction of imitation learning and structured prediction to no-regret online learning", v: "AISTATS 2011", arxiv: "1011.0686" },
    kelly2019hgdagger: { a: "M. Kelly, C. Sidrane, K. Driggs-Campbell, M. J. Kochenderfer", t: "HG-DAgger: Interactive imitation learning with human experts", v: "ICRA 2019", arxiv: "1810.02890" },
    ankile2026mulligan: { a: "L. Ankile, P. Dong, R. Bhowmik, A. Muppidi, D. D. Yuan, S. Song, C. Finn", t: "Mulligan: Performance-guided data collection for efficient on-robot learning", v: "2026", arxiv: "2610.05882" },
    ball2023rlpd: { a: "P. J. Ball, L. Smith, I. Kostrikov, S. Levine", t: "Efficient online reinforcement learning with offline data", v: "ICML 2023", arxiv: "2302.02948" },
    chen2021redq: { a: "X. Chen, C. Wang, Z. Zhou, K. W. Ross", t: "Randomized ensembled double Q-learning: Learning fast without a model", v: "ICLR 2021", arxiv: "2101.05982" },
    hiraoka2022droq: { a: "T. Hiraoka, T. Imagawa, T. Hashimoto, T. Onishi, Y. Tsuruoka", t: "Dropout Q-functions for doubly efficient reinforcement learning", v: "ICLR 2022", arxiv: "2110.02034" },
    luo2024serl: { a: "J. Luo, Z. Hu, C. Xu, Y. L. Tan, J. Berg, A. Sharma, S. Schaal, C. Finn, A. Gupta, S. Levine", t: "SERL: A software suite for sample-efficient robotic reinforcement learning", v: "ICRA 2024", arxiv: "2401.16013" },
    luo2025hilserl: { a: "J. Luo, C. Xu, J. Wu, S. Levine", t: "Precise and dexterous robotic manipulation via human-in-the-loop reinforcement learning", v: "Science Robotics 2025", arxiv: "2410.21845" },
    chen2025conrft: { a: "Y. Chen, S. Tian, S. Liu, Y. Zhou, H. Li, D. Zhao", t: "ConRFT: A reinforced fine-tuning method for VLA models via consistency policy", v: "RSS 2025", arxiv: "2502.05450" },
    dong2026expoft: { a: "P. Dong, K.-H. Hung, T. Gao, D. Sadigh, C. Finn", t: "EXPO-FT: Sample-efficient reinforcement learning finetuning for vision-language-action models", v: "2026", arxiv: "2605.25477" },
    hansenestruch2023idql: { a: "P. Hansen-Estruch, I. Kostrikov, M. Janner, J. G. Kuba, S. Levine", t: "IDQL: Implicit Q-learning as an actor-critic method with diffusion policies", v: "2023", arxiv: "2304.10573" },
    johannink2019residual: { a: "T. Johannink, S. Bahl, A. Nair, J. Luo, A. Kumar, M. Loskyll, J. A. Ojea, E. Solowjow, S. Levine", t: "Residual reinforcement learning for robot control", v: "ICRA 2019", arxiv: "1812.03201" },
    ankile2025resip: { a: "L. Ankile, A. Simeonov, I. Shenfeld, M. Torne, P. Agrawal", t: "From imitation to refinement: Residual RL for precise assembly", v: "ICRA 2025", arxiv: "2407.16677" },
    ankile2025resfit: { a: "L. Ankile, Z. Jiang, R. Duan, G. Shi, P. Abbeel, A. Nagabandi", t: "Residual off-policy RL for finetuning behavior cloning policies", v: "2025", arxiv: "2509.19301" },
    chi2023diffusion: { a: "C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, S. Song", t: "Diffusion policy: Visuomotor policy learning via action diffusion", v: "RSS 2023", arxiv: "2303.04137" },
    mnih2016a3c: { a: "V. Mnih, A. P. Badia, M. Mirza, A. Graves, T. Lillicrap, T. Harley, D. Silver, K. Kavukcuoglu", t: "Asynchronous methods for deep reinforcement learning", v: "ICML 2016", arxiv: "1602.01783" },
    kalashnikov2018qtopt: { a: "D. Kalashnikov, A. Irpan, P. Pastor, J. Ibarz, A. Herzog, E. Jang, D. Quillen, E. Holly, M. Kalakrishnan, V. Vanhoucke, S. Levine", t: "QT-Opt: Scalable deep reinforcement learning for vision-based robotic manipulation", v: "CoRL 2018", arxiv: "1806.10293" },
  },
  footer: {
    logos: [
      { src: "assets/icons/stanford_logo.svg", alt: "Stanford University" },
      { src: "assets/icons/iris_logo_horizontal.png", alt: "IRIS Lab", href: "https://irislab.stanford.edu" },
    ],
    links: [
      { label: "Code", href: "https://github.com/Aneeshers/live-imitation" },
      { label: "Tutorial", href: "https://github.com/Aneeshers/live-imitation/blob/master/docs/TUTORIAL.md" },
      { label: "Paper", href: "assets/live_imitation.pdf" },
    ],
  },
};
