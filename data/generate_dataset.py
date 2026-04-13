import pandas as pd
import random
import os

def generate_dataset(num_records=500):
    real_headlines = [
        "Government Announces New Economic Policy measures",
        "Global Markets rally as inflation Cools Down",
        "Senate passes bipartisan infrastructure bill to boost economy",
        "New study shows positive effects of exercise on mental health",
        "Tech company unveils next generation quantum computer",
        "Mayor outlines plan to improve city public transportation",
        "NASA announces new mission to explore Mars surface",
        "Researchers discover new species of deep sea marine life",
        "International coalition forms to address climate change crisis",
        "Quarterly earnings reports show steady growth in tech sector"
    ]

    real_bodies = [
        "In a press conference today, officials detailed the comprehensive strategy aimed at stabilizing the economy. The policy includes tax incentives for small businesses and infrastructure investments.",
        "Financial markets experienced significant gains following reports that inflation rates have slowed. Experts predict a steady recovery over the next few quarters if trends continue.",
        "The legislation, which received support from both sides of the aisle, allocates billions for highway repairs and broadband expansion across rural areas.",
        "A decade-long study published in a leading medical journal concludes that regular aerobic exercise significantly reduces symptoms of anxiety and depression.",
        "The newly revealed prototype boasts computing speeds exponentially faster than current supercomputers, potentially revolutionizing cryptography and materials science.",
        "City hall's latest proposal includes the addition of 50 new electric buses and the expansion of the subway lines to underserved neighborhoods.",
        "The space agency outlined its ambitious timeline to launch the rover, which will carry advanced instruments to search for signs of ancient microbial life.",
        "Marine biologists operating a remote submersible found the previously unknown creatures living near hydrothermal vents at depths of over 3000 meters.",
        "Leaders from 40 nations signed a historic pact to reduce carbon emissions by a targeted percentage over the next two decades.",
        "Major technology firms exceeded revenue expectations this quarter, driven largely by increased demand for cloud computing services and consumer electronics."
    ]

    fake_headlines = [
        "SHOCKING: Secret Government Alien Base Exposed in Nevada",
        "Miracle pill cures cancer overnight - doctors hate it!",
        "Celebrity caught in massive scandal that will ruin their career permanently",
        "Billionaire giving away free money to anyone who shares this post",
        "Scientists confirm Earth is actually flat after new space photos leak",
        "Local man discovers infinite free energy machine in his garage",
        "Vampires are real and living among us, whistleblower claims",
        "You won't believe what they are putting in your drinking water!",
        "Time traveler from 2050 warns of impending doom next week",
        "Ancient aliens built the pyramids and there's finally proof"
    ]

    fake_bodies = [
        "A whistleblower has leaked documents proving that a secret underground facility in the desert is housing extraterrestrial beings and their spaceships. The government is trying to hide the truth!",
        "A revolutionary new supplement made from exotic jungle plants is guaranteed to eliminate all forms of cancer in just 24 hours. Pharmaceutical companies are trying to ban it to protect their profits.",
        "You wont believe the photos we just received. A beloved Hollywood star has been secretly operating a massive criminal empire. This exposé will shock the world.",
        "Just click the link in our bio and provide your bank details, and a tech billionaire will transfer $10,000 directly into your account. Act now before the offer expires!",
        "NASA hackers have released unedited photos taken from the ISS that clearly show the Earth has an edge. All globe maps are an elaborate hoax organized by the elite.",
        "Using just household items and strong magnets, an inventor has created a device that generates endless electricity with zero cost. Energy companies are terrified.",
        "A former intelligence officer has come forward claiming that a secret society of immortal vampires secretly controls major financial institutions worldwide.",
        "Investigative journalists found that a mind-controlling chemical used by the military is being secretly pumped into municipal water supplies to keep citizens docile.",
        "A man claiming to be from the future appeared in Times Square today, warning that a massive asteroid will strike the Earth next Tuesday. He provided blurry photos as evidence.",
        "Archaeologists have allegedly uncovered a forgotten hieroglyphic text detailing how beings from the Sirius star system used anti-gravity technology to construct the Great Pyramid."
    ]

    data = []
    
    for _ in range(num_records):
        is_real = random.choice([True, False])
        if is_real:
            title = random.choice(real_headlines)
            text = random.choice(real_bodies) + " " + random.choice(["Reported by Reuters.", "Official statement.", "Verified sources confirm."])
            label = 1
        else:
            title = random.choice(fake_headlines)
            text = random.choice(fake_bodies) + " " + random.choice(["SHARE this before they take it down!", "Wake up sheeple!", "100% verified truth."])
            label = 0
            
        data.append({
            'title': title,
            'text': text,
            'label': label
        })
        
    df = pd.DataFrame(data)
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/news.csv', index=False)
    print(f"Dataset generated successfully! Shape: {df.shape}")

if __name__ == '__main__':
    generate_dataset()
