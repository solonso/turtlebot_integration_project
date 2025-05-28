#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/PointField.h>
#include <std_msgs/Header.h>

class PointCloudFilter
{
public:
    PointCloudFilter(ros::NodeHandle& nh)
    {
        // Carica i parametri dal Parameter Server
        nh.param("min_x", min_x_, -1.0);
        nh.param("max_x", max_x_, 1.0);
        nh.param("min_y", min_y_, -0.5);
        nh.param("max_y", max_y_, 0.5);
        nh.param("min_z", min_z_, 0.2);
        nh.param("max_z", max_z_, 1.5);

        // Inizializza publisher e subscriber
        pub_ = nh.advertise<sensor_msgs::PointCloud2>("/filtered_cloud", 1);
        sub_ = nh.subscribe("/point_cloud", 1, &PointCloudFilter::callback, this);
    }

private:
    void callback(const sensor_msgs::PointCloud2ConstPtr& msg)
    {
        sensor_msgs::PointCloud2 output;
        output.header = msg->header;
        output.height = 1;
        output.is_dense = false;
        output.is_bigendian = msg->is_bigendian;
        output.fields = msg->fields;
        output.point_step = msg->point_step;
        output.data.clear();

        size_t num_points = msg->width * msg->height;
        for (size_t i = 0; i < num_points; ++i)
        {
            const uint8_t* point_ptr = &msg->data[i * msg->point_step];

            float x = *reinterpret_cast<const float*>(point_ptr + msg->fields[0].offset);
            float y = *reinterpret_cast<const float*>(point_ptr + msg->fields[1].offset);
            float z = *reinterpret_cast<const float*>(point_ptr + msg->fields[2].offset);

            // Applica il filtro desiderato su x, y, z
            if (x > min_x_ && x < max_x_ &&
                y > min_y_ && y < max_y_ &&
                z > min_z_ && z < max_z_)
            {
                output.data.insert(output.data.end(), point_ptr, point_ptr + msg->point_step);
            }
        }

        output.width = output.data.size() / output.point_step;
        output.row_step = output.width * output.point_step;

        pub_.publish(output);
    }

    ros::Publisher pub_;
    ros::Subscriber sub_;
    double min_x_, max_x_, min_y_, max_y_, min_z_, max_z_;
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "pointcloud_filter");
    ros::NodeHandle nh("~");

    PointCloudFilter filter(nh);

    ros::spin();
    return 0;
}
