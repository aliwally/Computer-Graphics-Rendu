#include "ocv_utils.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <string>
#include<list>
#include <random>
using namespace cv;
using namespace std;


Mat affect_points_to_centres(list<float> centres, Mat m);

int main(int argc, char** argv)
{
    // ============================================================================
    // CommandLineParser: How to handle command-line arguments
    // ============================================================================
    // When you run a program from the terminal, you can pass arguments to it.
    // For example: ./kmeans -i=cat.jpg -k=5 --gt=ground_truth.jpg
    //
    // The CommandLineParser helps us extract and validate these arguments.
    //
    // HOW THE "keys" STRING WORKS:
    // Each line in curly braces {} defines one parameter with this format:
    // "{name aliases | default_value | description}"
    //
    // - name: The primary name for the parameter (e.g., "input", "k")
    // - aliases: Short versions you can use instead (e.g., "i" for "input")
    // - default_value: What value to use if the user doesn't provide this parameter
    //   * <none> means the parameter is REQUIRED (program will fail without it)
    //   * Empty string means the parameter is OPTIONAL
    //   * Any other value is used as the default
    // - description: Help text shown when user runs the program with --help
    //
    // IMPORTANT: SYNTAX FOR PASSING VALUES
    // OpenCV's CommandLineParser requires an EQUALS SIGN (=) to pass values:
    // ✓ CORRECT:   -i=cat.jpg  or  --input=cat.jpg
    // ✗ WRONG:     -i cat.jpg  (this treats -i as a boolean flag, "cat.jpg" ignored)
    //
    // EXAMPLES OF HOW TO USE THIS PROGRAM:
    // ./kmeans -i=cat.jpg -k=5                          (required parameters only)
    // ./kmeans --input=cat.jpg -k=5 --gt=truth.jpg      (with optional groundtruth)
    // ./kmeans --help                                   (shows help message)
    //
    // RETRIEVING THE VALUES:
    // After defining the parameters, use parser.get<Type>("name") to retrieve them:
    // - parser.get<String>("input") gets the filename as a string
    // - parser.get<int>("k") gets the number of clusters as an integer
    //
    // HOW TO ADD A NEW PARAMETER (Example: number of iterations):
    // 1. Add a new line in the "keys" string:
    //    "{iterations iter  |100    | maximum number of iterations }"
    //    This creates an optional parameter with default value 100
    //
    // 2. Retrieve it after parser.check():
    //    const int iterations = parser.get<int>("iterations");
    //
    // 3. Use it in your program, for example when calling kmeans:
    //    kmeans(data, k, labels, TermCriteria(..., iterations, ...), ...);
    //
    // 4. Users can now run: ./kmeans -i=cat.jpg -k=5 --iterations=200
    //    Remember: use = to pass the value!
    //

    // ./bin/kmeans -i=../data/images/cat.jpg -k=5 -gt=..data/images/cat.jpg --iterations=200
    // depuis build

    // Complete documentation can be found here
    // https://docs.opencv.org/4.6.0/d0/d2e/classcv_1_1CommandLineParser.html
    // ============================================================================

    const std::string keys =
        "{help h usage ?   |       | print this message   }"
        "{input i          |<none> | input image file     }"
        "{k                |<none> | number of clusters   }"
        "{groundtruth gt   |       | ground truth segmentation image (optional) }"
        "{iterations iter  |100    | maximum number of iterations }"; // added

    CommandLineParser parser(argc, argv, keys);
    parser.about("K-means clustering application");

    if (parser.has("help"))
    {
        parser.printMessage();
        return EXIT_SUCCESS;
    }

    const string imageFilename = parser.get<string>("input");
    const int k = parser.get<int>("k");
    const string groundTruthFilename = parser.get<string>("groundtruth");

    if (!parser.check())
    {
        parser.printErrors();
        return EXIT_FAILURE;
    }

    const int iterations = parser.get<int>("iterations"); // added

    // just for debugging, show the parsed arguments
    {
        cout << " Program called with the following arguments:" << endl;
        cout << " \timage file: " << imageFilename << endl;
        cout << " \tk: " << k << endl;
        if(!groundTruthFilename.empty()) cout << " \tground truth segmentation: " << groundTruthFilename << endl;
    }

    // load the color image to process from file
    Mat m = imread(imageFilename, cv::IMREAD_COLOR); //added

    // for debugging use the macro PRINT_MAT_INFO to print the info about the matrix, like size and type
    PRINT_MAT_INFO(m);

    // 1) to call kmeans we need to first convert the image into floats (CV_32F)
    // see the method Mat.convertTo()
    Mat temp_m;
    m.convertTo(temp_m,CV_32F); // added

    // 2) kmeans asks for a mono-dimensional list of "points". Our "points" are the pixels of the image that can be seen as 3D points
    // where each coordinate is one of the color channels (e.g. R, G, B). But they are organized as a 2D table, we need
    // to re-arrange them into a single vector.
    // see the method Mat.reshape(), it is similar to matlab's reshape function.
    temp_m = temp_m.reshape(0,temp_m.rows*temp_m.cols); // added
    PRINT_MAT_INFO(temp_m);
    // now we can call kmeans(...)
    //list<int> labels;
    Mat label;
    kmeans(temp_m,k,label,TermCriteria( TermCriteria::EPS+TermCriteria::COUNT, 1.0, iterations),10,KMEANS_RANDOM_CENTERS);
    PRINT_MAT_INFO(label);
    // added 
    //
    Mat image = label.reshape(0,(m.cols,m.rows));
    image.convertTo(image, CV_8UC1, 255.0/(k-1));

    // k-means

    int min = 0;
    int max = 255;
    random_data rd;
    mt19937 gen(rd());
    uniform_int_distribution<> distrib(min,max);
    // reaffect_pixels();
    list<float> centres; // les k centres
    for (int i=1; i<=k; i++){
        centres.push_back(distrib(gen));
    }
    Mat labels = affect_points_to_centres(centres,temp_m);
    // Centres modifiés
    list<float> nouv_centroide;
    int ind = 0;
    for(int l =0; l<centres.size(); l++){
        float moyenne = 0;
        int nb = 1;
        for(int i = 0; i < labels.rows; ++i){
            for(int j = 0; j < labels.cols; ++j){
                if (labels.at<unsigned char>(i,j)==ind){
                    moyenne += image.at<unsigned char>(i,j);
                    nb += 1; 
                }
                ind += 1;
            }
        }
        moyenne = (float)moyenne / (float)nb;
        nouv_centroide[ind] = (float) moyenne;
    }

    bool modifie = true ;
    while(modifie){
        // 
        labels = affect_points_to_centres(nouv_centroide, temp_m);
        // Centres modifiés
        ind = 0;
        centres = nouv_centroide;
        for(int l =0; l<centres.size(); l++){
            float moyenne = 0;
            int nb = 1;
            for(int i = 0; i < labels.rows; ++i){
                for(int j = 0; j < labels.cols; ++j){
                    if (labels.at<unsigned char>(i,j)==ind){
                        moyenne += image.at<unsigned char>(i,j);
                        nb += 1; 
                    }
                    ind += 1;
                }
            }
            moyenne = (float)moyenne / (float)nb;
            nouv_centroide[ind] = moyenne;
        }
        // calculer la dstance entre les differents centroide
        float distance = 0;
        for (int i=0; i<nouv_centroide.size();++i ) {
            distance = distance + abs(centres(i)-nouv_centroide(i));
        }
        if (distance<50) {
            modifie = false;
        }
    }
    //

    if(!groundTruthFilename.empty()) {
        Mat m_gt = imread(groundTruthFilename, cv::IMREAD_COLOR);
        //Mat m_gt;
        //cv::bitwise_not(gt,m_gt);
        m_gt.convertTo(m_gt, CV_8UC1);
        int TP = 0;
        int FP = 0;
        int FN = 0;
        double DSC =0;
        for(int i = 0; i < image.rows; ++i)
        {
            for(int j = 0; j < image.cols; ++j)
            {
                if (image.at<unsigned char>(i,j)==0 && m_gt.at<unsigned char>(i,j)==0) 
                {
                    TP = TP +1;
                }
                if (image.at<unsigned char>(i,j)==0 && m_gt.at<unsigned char>(i,j)==255) 
                {
                    FP = FP +1;
                }
                if (image.at<unsigned char>(i,j)==255 && m_gt.at<unsigned char>(i,j)==0) 
                {
                    FN = FN +1;
                }
            }
        }
        DSC = (float)(2*TP) / (float)(2*TP+FP+FN);
        cout << " \tLA QUALITE: " << DSC  << endl;
    }
    PRINT_MAT_INFO(image);
    

    // Create a window for display.
    namedWindow("Display window", cv::WINDOW_AUTOSIZE);
    // Show our image inside it.
    imshow("Display window", image);

    // Wait for a keystroke in the window
    waitKey(0);

    return EXIT_SUCCESS;
}

Mat affect_points_to_centres(list<float> centres, Mat m){
    Mat labels;
    labels.create(m.rows,m.cols,CV_8UC(1));
    //1ere iteration pour centre
    for(int i = 0; i < m.rows; ++i){
        for(int j = 0; j < m.cols; ++j){
            int p = m.at<unsigned char>(i,j);
            //list<int> distance; // la liste de distance dans laquelle on va chrcher un min
            float distance = 255;
            int l = 0;
            int label_pixel = 0;
            for(float centroide: centres){ 
                l = l+1;
                float d1 = (float)p-centroide;
                //int d2 = p[1]-centroide[1];
                //int d3 = p[2]-centroide[2];
                //float moyenne = (float)(d1+d2+d3)/(float)3;
                float moyenne = (float)d1;
                if(moyenne < distance){
                    distance = moyenne;
                    label_pixel = l;
                } 
            }
            labels.at<unsigned char>(i,j) = label_pixel;
        }
    }
    return labels;
}