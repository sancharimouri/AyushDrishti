package org.ayushdrishti

import java.util.Locale

/**
 * Every user-facing string in English and Hindi (ASHA/ANM workers). The Hindi wording is a first draft
 * in plain everyday Hindi: it needs review by a native speaker and a health worker before field use.
 */
enum class Lang { EN, HI }

object Texts {
    var lang: Lang = if (Locale.getDefault().language == "hi") Lang.HI else Lang.EN

    private val t: Map<String, Pair<String, String>> = mapOf(
        // navigation and common
        "nav_home" to ("Home" to "होम"),
        "nav_history" to ("History" to "रिकॉर्ड"),
        "nav_learn" to ("Learn" to "जानें"),
        "nav_settings" to ("Settings" to "सेटिंग्स"),
        "back" to ("Back" to "वापस"),
        "close" to ("Close" to "बंद करें"),
        "safety" to ("Screening aid, not a diagnosis." to "यह जाँच में मदद है, निदान नहीं।"),
        "safety_link" to ("How it works" to "कैसे काम करता है"),
        "error" to ("Something went wrong" to "कुछ गड़बड़ हो गई"),
        "models_missing" to ("The screening models could not be loaded:" to "जाँच के मॉडल लोड नहीं हो सके:"),
        "right_eye" to ("Right eye" to "दाईं आँख"),
        "left_eye" to ("Left eye" to "बाईं आँख"),
        "optional" to ("optional" to "वैकल्पिक"),

        // home
        "greeting" to ("Namaste" to "नमस्ते"),
        "home_sub" to ("Diabetic eye screening with a clip-on lens" to "क्लिप-ऑन लेंस से डायबिटीज़ की आँखों की जाँच"),
        "badge_offline" to ("Works without internet" to "बिना इंटरनेट चलता है"),
        "badge_private" to ("Photos stay on this phone" to "फ़ोटो इसी फ़ोन में रहती हैं"),
        "start_title" to ("Screen an eye" to "आँख की जाँच करें"),
        "start_body" to ("Photograph the retina through the clip-on lens. The result comes in a few seconds, on this phone." to
            "क्लिप-ऑन लेंस से रेटिना की फ़ोटो लें। नतीजा कुछ ही सेकंड में, इसी फ़ोन पर मिलेगा।"),
        "start_button" to ("Start screening" to "जाँच शुरू करें"),
        "today" to ("Today" to "आज"),
        "screened" to ("screened" to "जाँचें"),
        "referred" to ("referred" to "रेफ़र"),
        "recent" to ("Recent screenings" to "हाल की जाँचें"),
        "see_all" to ("See all" to "सब देखें"),
        "no_screenings" to ("No screenings yet. Your results will appear here, saved only on this phone." to
            "अभी कोई जाँच नहीं हुई। आपकी जाँचें यहाँ दिखेंगी, सिर्फ़ इसी फ़ोन में सेव।"),
        "learn_card_title" to ("How AyushDrishti works" to "आयुषदृष्टि कैसे काम करता है"),
        "learn_card_body" to ("Six steps, from the photo to the advice. Read before your first screening." to
            "फ़ोटो से सलाह तक, छह कदम। पहली जाँच से पहले ज़रूर पढ़ें।"),
        "unnamed" to ("Unnamed patient" to "बिना नाम का मरीज़"),

        // new screening
        "new_title" to ("New screening" to "नई जाँच"),
        "new_intro" to ("For people with diabetes. Photograph one eye at a time." to "डायबिटीज़ वाले लोगों के लिए। एक बार में एक आँख की फ़ोटो लें।"),
        "patient_name" to ("Patient name or ID" to "मरीज़ का नाम या ID"),
        "patient_age" to ("Age" to "उम्र"),
        "which_eye" to ("Which eye?" to "कौन सी आँख?"),
        "diabetes_for" to ("Diabetes for how long?" to "डायबिटीज़ कितने समय से है?"),
        "dy_lt5" to ("Under 5 years" to "5 साल से कम"),
        "dy_5_10" to ("5 to 10 years" to "5 से 10 साल"),
        "dy_gt10" to ("Over 10 years" to "10 साल से ज़्यादा"),
        "dy_unknown" to ("Not known" to "पता नहीं"),
        "like_this" to ("A good photo looks like this" to "अच्छी फ़ोटो ऐसी दिखती है"),
        "tip1" to ("Dim the room; the pupil opens wider in low light." to "कमरे की रोशनी कम करें; कम रोशनी में पुतली बड़ी होती है।"),
        "tip2" to ("Turn on the torch and hold the lens 2–3 cm from the eye." to "टॉर्च चालू करें और लेंस को आँख से 2–3 सेमी दूर रखें।"),
        "tip3" to ("Fill the circle with the orange retina, then hold still." to "नारंगी रेटिना से गोला भरें, फिर स्थिर रहें।"),
        "take_photo" to ("Take photo" to "फ़ोटो लें"),
        "choose_photo" to ("Choose a saved photo" to "सेव की हुई फ़ोटो चुनें"),

        // camera
        "camera_needed" to ("The camera is needed to photograph the retina." to "रेटिना की फ़ोटो के लिए कैमरा चाहिए।"),
        "allow_camera" to ("Allow camera" to "कैमरा की अनुमति दें"),
        "fill_circle" to ("Fill the circle with the retina" to "रेटिना से गोला भरें"),
        "torch" to ("Torch" to "टॉर्च"),
        "capture" to ("Capture" to "फ़ोटो लें"),

        // processing
        "working_title" to ("Checking the photo" to "फ़ोटो की जाँच हो रही है"),
        "working_sub" to ("On this phone. No internet needed." to "इसी फ़ोन पर। इंटरनेट की ज़रूरत नहीं।"),
        "step_preprocess" to ("Finding the retina" to "रेटिना ढूँढना"),
        "step_quality_stage1" to ("Checking light and focus" to "रोशनी और फ़ोकस जाँचना"),
        "step_fda" to ("Matching the camera style" to "कैमरे का रंग-रूप मिलाना"),
        "step_dr_int8" to ("Grading the retina" to "रेटिना का ग्रेड तय करना"),
        "step_quality_stage2" to ("Checking photo quality" to "फ़ोटो की क्वालिटी जाँचना"),
        "step_gradcam" to ("Marking where it looked" to "देखी गई जगहों को चिह्नित करना"),

        // result
        "result_title" to ("Result" to "नतीजा"),
        "out_urgent" to ("Refer urgently" to "तुरंत रेफ़र करें"),
        "out_refer" to ("Refer to an eye doctor" to "आँखों के डॉक्टर के पास रेफ़र करें"),
        "out_clear" to ("No referable retinopathy" to "रेफ़र करने लायक रेटिनोपैथी नहीं"),
        "out_retake" to ("Retake the photo" to "फ़ोटो दोबारा लें"),
        "photo" to ("Photo" to "फ़ोटो"),
        "heatmap" to ("Where the model looked" to "मॉडल ने कहाँ देखा"),
        "heat_note" to ("An attention aid, not a lesion map. It can highlight the optic disc or healthy areas; the result never depends on it." to
            "यह सिर्फ़ ध्यान दिलाने का साधन है, घाव का नक्शा नहीं। यह ऑप्टिक डिस्क या स्वस्थ हिस्सों को भी दिखा सकता है; नतीजा इस पर निर्भर नहीं करता।"),
        "est_grade" to ("Estimated grade" to "अनुमानित ग्रेड"),
        "chance" to ("Chance of referable DR" to "रेफ़र करने लायक DR की संभावना"),
        "refer_line" to ("refer at" to "रेफ़र जब"),
        "next_step" to ("Next step" to "अगला कदम"),
        "not_rule_out" to ("This does not rule out eye disease. Screen again as advised, or sooner if vision changes." to
            "इससे आँख की बीमारी पूरी तरह खारिज नहीं होती। सलाह के अनुसार दोबारा जाँच कराएँ, या नज़र बदले तो पहले।"),
        "graded_in" to ("Graded on this phone in" to "इसी फ़ोन पर जाँच में लगा समय:"),
        "nothing_uploaded" to ("nothing was uploaded" to "कुछ भी अपलोड नहीं हुआ"),
        "other_eye" to ("Screen the other eye" to "दूसरी आँख की जाँच करें"),
        "done" to ("Done" to "हो गया"),
        "grade_probs" to ("Grade probabilities" to "ग्रेड की संभावनाएँ"),
        "details" to ("Details" to "विवरण"),
        "delete" to ("Delete this screening" to "यह जाँच मिटाएँ"),

        // retake
        "retake_why" to ("What went wrong" to "क्या गड़बड़ हुई"),
        "good_example" to ("Like this" to "ऐसी"),
        "bad_example" to ("Not like this" to "ऐसी नहीं"),
        "retake_button" to ("Retake photo" to "फ़ोटो दोबारा लें"),
        "retake_no_retina" to ("No retina found. Centre the pupil in the circle and fill it with the orange retina." to
            "रेटिना नहीं दिखी। पुतली को गोले के बीच में रखें और नारंगी रेटिना से गोला भरें।"),
        "retake_dark" to ("Too dark. Turn on the torch, hold the lens closer and keep it steady." to
            "बहुत अंधेरा। टॉर्च चालू करें, लेंस पास रखें और स्थिर रखें।"),
        "retake_bright" to ("Too bright, or a glare spot. Tilt the phone slightly to move the reflection." to
            "बहुत ज़्यादा रोशनी या चमक। फ़ोन को थोड़ा झुकाएँ ताकि चमक हट जाए।"),
        "retake_blur" to ("Blurred. Keep the phone still and let the camera focus before you capture." to
            "धुंधली फ़ोटो। फ़ोन स्थिर रखें और फ़ोटो लेने से पहले कैमरे को फ़ोकस होने दें।"),
        "retake_borderline" to ("The result is borderline. Take two new photos of the same eye; if it is still borderline, the eye will be referred." to
            "नतीजा सीमा पर है। उसी आँख की दो नई फ़ोटो लें; अगर फिर भी सीमा पर रहा तो आँख रेफ़र की जाएगी।"),
        "photo_n" to ("Photo %d of %d, same eye" to "फ़ोटो %d / %d, वही आँख"),
        "retake_ungradable" to ("Not clear enough to grade. Clean the lens and try again." to
            "जाँच के लिए फ़ोटो साफ़ नहीं है। लेंस साफ़ करके फिर कोशिश करें।"),

        // history
        "history_title" to ("History" to "रिकॉर्ड"),
        "history_sub" to ("Saved only on this phone." to "सिर्फ़ इसी फ़ोन में सेव।"),

        // learn
        "learn_title" to ("How it works" to "कैसे काम करता है"),
        "learn_intro" to ("Every step runs on this phone. The photo is never sent anywhere." to
            "हर कदम इसी फ़ोन पर चलता है। फ़ोटो कहीं नहीं भेजी जाती।"),
        "l1t" to ("1. Find the retina" to "1. रेटिना ढूँढना"),
        "l1b" to ("The app cuts out the round retina and makes it the same size as the photos the model learned from." to
            "ऐप गोल रेटिना को काटकर उसी आकार का बनाता है जिस पर मॉडल ने सीखा है।"),
        "l2t" to ("2. Check light and focus" to "2. रोशनी और फ़ोकस जाँचना"),
        "l2b" to ("Photos that are too dark, too bright or blurred are sent back, with advice on how to retake them." to
            "बहुत अंधेरी, बहुत चमकीली या धुंधली फ़ोटो लौटा दी जाती है, दोबारा लेने की सलाह के साथ।"),
        "l3t" to ("3. Match the camera" to "3. कैमरे से मिलाना"),
        "l3b" to ("Every phone camera has its own colours. The app shifts them to the colours the model knows (Fourier Domain Adaptation)." to
            "हर फ़ोन कैमरे के रंग अलग होते हैं। ऐप उन्हें उन रंगों में बदलता है जिन्हें मॉडल पहचानता है (फ़ूरिये डोमेन अडैप्टेशन)।"),
        "l4t" to ("4. Grade the retina" to "4. रेटिना का ग्रेड"),
        "l4b" to ("A small AI model (1.6 MB) gives a grade from 0 (no disease) to 4 (most severe)." to
            "एक छोटा AI मॉडल (1.6 MB) 0 (कोई बीमारी नहीं) से 4 (सबसे गंभीर) तक ग्रेड देता है।"),
        "l5t" to ("5. Check again" to "5. दोबारा जाँच"),
        "l5b" to ("A second check catches photos that are not clear enough. It never turns away an eye that needs referral." to
            "दूसरी जाँच साफ़ न होने वाली फ़ोटो पकड़ती है। रेफ़र करने लायक आँख को यह कभी नहीं लौटाती।"),
        "l6t" to ("6. Show where it looked" to "6. दिखाना कि कहाँ देखा"),
        "l6b" to ("A heatmap (Grad-CAM++) shows where the model looked. It is an attention aid, not a map of lesions." to
            "हीटमैप (Grad-CAM++) दिखाता है कि मॉडल ने कहाँ देखा। यह ध्यान दिलाने का साधन है, घावों का नक्शा नहीं।"),
        "grades_title" to ("The five grades" to "पाँच ग्रेड"),
        "refer_rule" to ("Grades 2, 3 and 4 are referred to an eye doctor. Grades 0 and 1 are screened again in a year." to
            "ग्रेड 2, 3 और 4 को आँखों के डॉक्टर के पास भेजा जाता है। ग्रेड 0 और 1 की एक साल बाद फिर जाँच होती है।"),

        // settings
        "settings_title" to ("Settings" to "सेटिंग्स"),
        "language" to ("Language" to "भाषा"),
        "benchmark" to ("Test this phone's speed" to "इस फ़ोन की गति जाँचें"),
        "benchmark_sub" to ("20 screenings of a sample photo, about a minute" to "एक नमूना फ़ोटो की 20 जाँचें, लगभग एक मिनट"),
        "bench_running" to ("Testing… keep the app open" to "जाँच चल रही है… ऐप खुला रखें"),
        "bench_result" to ("per screening (median)" to "प्रति जाँच (मध्यिका)"),
        "about_models" to ("About the models" to "मॉडल के बारे में"),
        "privacy_title" to ("Privacy" to "गोपनीयता"),
        "privacy_body" to ("AyushDrishti has no internet permission. Android itself stops it from sending photos or results anywhere." to
            "आयुषदृष्टि के पास इंटरनेट की अनुमति ही नहीं है। Android खुद इसे फ़ोटो या नतीजे कहीं भेजने से रोकता है।"),
        "clear_history" to ("Delete all saved screenings" to "सभी सेव जाँचें मिटाएँ"),
        "cleared" to ("All screenings deleted" to "सभी जाँचें मिटा दी गईं"),
        "confirm_clear" to ("Tap again to confirm" to "पक्का करने के लिए फिर से दबाएँ"),
        "disclaimer" to ("A research prototype for screening, not a medical device. Anyone referred must see an eye doctor." to
            "यह जाँच के लिए एक शोध प्रोटोटाइप है, चिकित्सा उपकरण नहीं। जिसे रेफ़र किया जाए, उसे आँखों के डॉक्टर को ज़रूर दिखाएँ।"),
        "version" to ("Version" to "संस्करण"),
        "lang_switch" to ("हिंदी" to "English"),
    )

    /** Grade names and next steps (same meaning as app_config.json "grades", which stays the English source). */
    val gradesHi = listOf(
        "कोई DR नहीं" to "12 महीने में नियमित जाँच",
        "हल्का NPDR" to "जल्दी निगरानी और शुगर नियंत्रण (6-12 महीने)",
        "मध्यम NPDR" to "प्राथमिक स्वास्थ्य केंद्र (PHC) के नेत्र विशेषज्ञ के पास रेफ़र करें",
        "गंभीर NPDR" to "तुरंत विशेषज्ञ नेत्र अस्पताल में रेफ़र करें",
        "प्रोलिफ़ेरेटिव DR" to "तुरंत आपातकालीन रेफ़रल (दृष्टि जाने का ख़तरा)",
    )

    /** One-line plain description of each grade, for the Learn screen. */
    val gradeHints = listOf(
        "Healthy retina" to "स्वस्थ रेटिना",
        "A few tiny red dots" to "कुछ बहुत छोटे लाल बिंदु",
        "Bleeding spots and yellow patches" to "खून के धब्बे और पीले निशान",
        "Many bleeding spots in all parts" to "हर हिस्से में खून के कई धब्बे",
        "New fragile vessels, or bleeding inside the eye" to "नई कमज़ोर नसें, या आँख के अंदर खून",
    )

    operator fun get(key: String): String = t.getValue(key).let { if (lang == Lang.HI) it.second else it.first }
    fun pick(p: Pair<String, String>) = if (lang == Lang.HI) p.second else p.first
}
