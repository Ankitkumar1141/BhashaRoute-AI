"""Build balanced, shuffled training pairs from a closed fictional vocabulary."""
import json
import random
from pathlib import Path
from audit import audit

def variants(s):
    return s.split("|")

# Scenarios vary independently of the routing intent within each group.
blocks = [
    ("English", "the ticket|my grocery order|the cab ride|a subscription|the electricity bill|a recharge",
     "the vendor|the other side|the shop|the payee|the seller|the merchant",
     "the app|the web portal|mobile banking|the payment app|the bank website|the wallet",
     [
      "I got a debit alert but {} sees no money|Payment shows done, still nothing at {}|The money left my bank but never reached {}",
      "Two deductions for {} even though I paid once|Why did I get charged again for {}|The same debit for {} appeared twice",
      "Where is the refund for {} after cancellation|Still waiting for a reversal after payment failed for {}|They issued a refund for {} but it hasn't landed",
      "I never approved the debit for {}|Someone used my wallet for {} without asking|I did not make either of the two payments for {}",
      "The login code for {} never comes|I reset the password but {} still won't let me in|My sign-in on {} is blocked",
      "How do I view a statement in {}|I have a question about fees in {}|Can I change the display language in {}"
     ], "Please check this. |Just following up. |", " Please help.| What should I do?|"),
    ("Hinglish", "ticket|grocery order|taxi ride|subscription|bijli bill|recharge",
     "shop wale|receiver|paise lene wale|merchant|vendor|dusre bande",
     "app|web portal|mobile banking|payment app|bank website|wallet",
     [
      "Mere paise gaye par {} ko kuch nhi mila|Success dikha raha hai lekin {} ke paas paisa nahi aaya|Balance kam hua par {} ko credit nahi hua",
      "{} ka paisa do baar kat gya|{} ki ek payment pe double debit kyu|{} ke liye ek payment pe do deduction hue",
      "{} cancel hua par refund abhi tak nhi aaya|{} ka payment fail hua reversal kab aayega|{} ka refund process ho gaya lekin balance same hai",
      "{} ka payment mera nahi hai|Maine {} ke liye kabhi haan nahi bola fir bhi paise kate|{} ke dono debit kisi aur ne kiye maine nahi",
      "{} pe login otp nhi milta|Password badla fir bhi {} me sign in nahi hota|{} ka login block hai",
      "{} me statement kahan hai|{} ki fees bata do|{} ka language change kar sakte hain kya"
     ], "Ek baat hai. |Zara dekho. |", " Pls help.| Ab kya karu?|"),
    ("Hindi", "टिकट|राशन|टैक्सी|सदस्यता|बिजली के बिल|रिचार्ज",
     "दुकानदार|विक्रेता|सामने वाले|पैसे पाने वाले|दूसरे पक्ष|प्राप्तकर्ता",
     "ऐप|पोर्टल|मोबाइल बैंकिंग|भुगतान ऐप|बैंक की वेबसाइट|वॉलेट",
     [
      "रकम कट गई पर {} को नहीं मिली|सफल लिखा है पर {} तक पैसा नहीं पहुँचा|मेरा पैसा निकला पर {} के खाते में नहीं आया",
      "{} का पैसा दो बार कट गया|{} के लिए एक भुगतान किया फिर दो बार कटौती क्यों|{} की रकम दोबारा काट ली गई",
      "{} का रिफंड अभी तक नहीं आया|{} का भुगतान विफल हुआ पैसा कब लौटेगा|{} के पैसे वापस भेजे गए लेकिन मुझे नहीं मिले",
      "{} के लिए मैंने भुगतान नहीं किया फिर भी पैसे कटे|किसी और ने बिना पूछे {} के पैसे मेरे कार्ड से दिए|{} के दोनों भुगतान मेरी अनुमति के बिना हुए",
      "{} में प्रवेश का कोड नहीं आता|पासवर्ड बदलकर भी {} में लॉगिन नहीं हो रहा|{} में लॉगिन बंद है",
      "{} में खाता विवरण कहाँ है|{} का शुल्क कितना है|{} की भाषा कैसे बदलूँ"
     ], "कृपया देखिए। |एक सवाल है। |", " मदद करें।| क्या करूँ?|")
]
labels = "recipient_missing duplicate refund unauthorized access review".split()
rng = random.Random(2026)
rows = [json.loads(s) for s in Path("routing_pairs.jsonl").read_text(encoding="utf8").splitlines()]
for lang, purchases, recipients, channels, templates, starts, ends in blocks:
    for i, label in enumerate(labels):
        slots = recipients if i==0 else channels if i>=4 else purchases
        for template in variants(templates[i]):
            for slot in variants(slots):
                core = template.format(slot)
                for j in range(3):
                    text = variants(starts)[j]+core+variants(ends)[j]
                    rows.append(dict(prompt=text,completion=label))
rng.shuffle(rows)
out = Path("bhasharoute.jsonl")
out.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows),encoding="utf8")
report = audit(out)
print(report)
assert not report["flags"] and not report["absent"] and report["unique"]==1116
